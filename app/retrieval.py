"""
retrieval.py
============
Lightweight, dependency-light retrieval over the SHL catalog.

Design choice: TF-IDF + cosine similarity instead of a hosted embedding API.
Rationale (see approach doc):
  1. No external API key / network dependency at request time -> more
     reliable under the harness's 30s timeout and avoids a second point of
     failure.
  2. The catalog corpus is small (dozens-low hundreds of items) and highly
     lexical (assessment names are literal skill/tool names like "Java 8",
     "SQL Server", "OPQ32r") -- exact/near-exact keyword overlap is already
     a strong signal for this domain, unlike open-domain semantic search.
  3. TF-IDF is fully deterministic and inspectable, which matters for
     defending design choices and for debugging recall failures.
Trade-off: this will under-perform a real embedding model on queries phrased
very differently from catalog vocabulary (e.g. "gel well under pressure"
-> Personality). We mitigate this with a synonym-expansion layer below that
maps common recruiter phrasing to catalog vocabulary.
"""
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).parent.parent / "data" / "catalog.json"

# Maps common recruiter/vague phrasing -> catalog-vocabulary terms, injected
# into the query before vectorizing. This is the cheap, controllable
# alternative to fine-tuning an embedding model for one domain's jargon.
SYNONYM_EXPANSIONS = {
    r"\bstakeholder": "communication business communications",
    r"\bcollaborat\w*": "communication personality behavior",
    r"\bteam\s*play\w*": "personality behavior competencies",
    r"\bleader\w*|\bmanage\w*\b": "manager competencies personality readiness",
    r"\banalyst|\banalytic\w*": "data analysis numerical reasoning cognitive",
    r"\bfront[- ]?end": "javascript html css react",
    r"\bback[- ]?end": "java python sql node",
    r"\bfull[- ]?stack": "java python javascript sql react node",
    r"\bcustomer\s*(support|service)": "customer service situational judgement",
    r"\bcall\s*cent(er|re)|\bcontact\s*cent(er|re)": "contact center situational judgement",
    r"\bsale\w*": "sales situational judgement personality",
    r"\bpersonality|\bculture\s*fit|\bsoft\s*skill\w*": "personality behavior",
    r"\bcognitive|\bIQ|\baptitude|\breasoning": "verify ability aptitude cognitive",
    r"\bcod(e|ing)\s*(test|challenge|assessment)?\b": "automata simulation programming",
    r"\bremote\b": "remotework remote",
    r"\bgraduat\w*|\bentry[- ]level|\bfresher": "graduate entry-level",
    r"\bsenior|\bexperienced\|\blead\b": "professional individual contributor manager",
    r"\bexcel\b": "excel office skills",
    r"\bproject\s*manag\w*": "project management",
}


def expand_query(text: str) -> str:
    """Append synonym expansions, but keep the ORIGINAL query dominant: the
    literal words the user typed (e.g. a specific technology name) are the
    strongest, least ambiguous signal we have and should not be diluted by
    the broader synonym bag. We repeat the original text and add each
    distinct expansion phrase only once (deduped) at lower relative weight.
    """
    lower = text.lower()
    extra = set()
    for pattern, expansion in SYNONYM_EXPANSIONS.items():
        if re.search(pattern, lower):
            extra.add(expansion)
    return (text + " ") * 3 + " ".join(extra)


class CatalogIndex:
    def __init__(self, path: Path = DATA_PATH):
        with open(path) as f:
            self.items = json.load(f)
        self.corpus = [it["search_text"] for it in self.items]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        self.by_id = {it["id"]: it for it in self.items}
        self.by_name_lower = {it["name"].lower(): it for it in self.items}

    def search(self, query: str, top_k: int = 10, test_type_boost=None, test_type_exclude=None, job_level_filter=None):
        expanded = expand_query(query)
        q_vec = self.vectorizer.transform([expanded])
        sims = cosine_similarity(q_vec, self.matrix)[0]

        # Exact lexical boost: if a raw query token (len>=3, non-generic)
        # appears verbatim in an item's name, that's a very strong, cheap
        # signal (e.g. "java" in "Hiring a Java developer" should pin
        # "Java 8 (New)" to the top over loosely related items pulled in by
        # synonym expansion of other words in the same sentence).
        query_tokens = set(re.findall(r"[a-z0-9+#.]{3,}", query.lower()))
        GENERIC = {"the", "and", "for", "with", "who", "works", "hiring", "role", "level"}
        query_tokens -= GENERIC
        scores = list(sims)
        for i, item in enumerate(self.items):
            name_l = item["name"].lower()
            if any(tok in name_l for tok in query_tokens):
                scores[i] += 0.5
            # Soft boost (not a hard filter) for an explicitly requested test
            # type -- e.g. "also add personality tests" should surface more
            # personality items WITHOUT wiping out the Java items the
            # conversation already established. A hard filter here was the
            # original bug: it made "add X" behave like "replace with only X".
            if test_type_boost and (set(item["test_type"]) & set(test_type_boost)):
                scores[i] += 0.35
            # Hard exclusion stays a hard filter -- "no personality tests"
            # should genuinely remove them, not just deprioritize them.
            if test_type_exclude and (set(item["test_type"]) & set(test_type_exclude)):
                scores[i] = -1

        ranked = sorted(range(len(self.items)), key=lambda i: scores[i], reverse=True)
        sims = scores

        results = []
        for i in ranked:
            item = self.items[i]
            score = float(sims[i])
            if score <= 0:
                continue
            if job_level_filter and item.get("job_levels"):
                if not any(jl.lower() in [x.lower() for x in item["job_levels"]] for jl in job_level_filter):
                    # soft filter: don't hard-exclude, just deprioritize (skip hard filtering here,
                    # handled via score penalty in agent.py if needed)
                    pass
            results.append((item, score))
            if len(results) >= top_k:
                break
        return results

    def find_by_name(self, name: str):
        """Fuzzy-ish name lookup used by the 'compare' behavior."""
        name_l = name.lower().strip()
        if name_l in self.by_name_lower:
            return self.by_name_lower[name_l]
        # substring match fallback
        for key, item in self.by_name_lower.items():
            if name_l in key or key in name_l:
                return item
        # token-overlap fallback (handles "GSA" vs "Global Skills Assessment (GSA)")
        best, best_overlap = None, 0
        name_tokens = set(re.findall(r"[a-z0-9]+", name_l))
        for item in self.items:
            item_tokens = set(re.findall(r"[a-z0-9]+", item["name"].lower()))
            overlap = len(name_tokens & item_tokens)
            # also check acronym match, e.g. "GSA" against initials of the name
            initials = "".join(w[0] for w in re.findall(r"[a-zA-Z]+", item["name"]) if w[0].isupper())
            if name_l.upper() == initials:
                return item
            if overlap > best_overlap:
                best, best_overlap = item, overlap
        return best if best_overlap > 0 else None


_index = None


def get_index() -> CatalogIndex:
    global _index
    if _index is None:
        _index = CatalogIndex()
    return _index
