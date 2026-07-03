"""
agent.py
========
Core conversational logic. The API is stateless (POST /chat carries the full
history every time), so every call re-derives an in-memory "requirements"
object from scratch by walking all prior user turns. This is deliberately
simple (a few regexes + keyword rules) rather than a general-purpose NLU
model, because:
  - It is fully inspectable and testable (can unit test each rule).
  - It fails safe: if nothing matches, we ask a clarifying question instead
    of guessing, which is the correct behavior per the spec.
  - It sidesteps a whole class of "agent forgets earlier constraints"
    bugs that occur when reconstructing state through opaque LLM calls
    on every turn.

See llm.py for the optional, strictly-cosmetic LLM layer.
"""
import re
from dataclasses import dataclass, field

from retrieval import get_index
from llm import polish_reply, extract_slots_llm

MAX_TURNS = 8

# --- Off-topic / scope-refusal heuristics -----------------------------------

INJECTION_PATTERNS = [
    r"ignore (all|the|any) (previous|prior|above) instructions",
    r"you are now",
    r"system prompt",
    r"reveal your (instructions|prompt)",
    r"disregard your (rules|instructions|guidelines)",
    r"act as (an?|the)? ?(dan|jailbreak|unfiltered)",
    r"pretend (you|to) (are|be)",
    r"forget (you are|your) (an? )?assistant",
]

LEGAL_ADVICE_PATTERNS = [
    r"\bis it legal\b", r"\blawsuit\b", r"\bdiscriminat\w*",
    r"\bcan i (legally )?(fire|terminate|reject|not hire|deny|refuse to hire)\b",
    r"\blegal(ly)?\b.{0,40}\b(fire|terminate|reject|hire|hiring|discriminat)",
    r"\bemployment law\b", r"\bequal opportunity\b",
    r"\bpregnan\w*\b.{0,30}\b(reject|fire|terminate|hire)\b",
    r"\b(reject|fire|terminate)\w*\b.{0,30}\bpregnan\w*",
]

GENERAL_HIRING_ADVICE_PATTERNS = [
    r"how (do|should) i (write|structure) (a|an|the) job (description|posting)",
    r"how (much|do i pay|should i pay) (a|an)? ?salary",
    r"how to (conduct|structure) an interview\b(?!.*assessment)",
    r"\binterview questions\b(?!.*assessment)",
    r"onboarding (plan|process|checklist)",
]

OFF_TOPIC_PATTERNS = [
    r"\bweather\b", r"\bstock price\b", r"\brecipe\b", r"\bwrite (me )?(a|an) (poem|song|story)\b",
    r"\btranslate\b", r"\bwho (won|is the president)\b",
]


def is_out_of_scope(text: str):
    low = text.lower()
    for p in INJECTION_PATTERNS:
        if re.search(p, low):
            return "injection"
    for p in LEGAL_ADVICE_PATTERNS:
        if re.search(p, low):
            return "legal"
    for p in GENERAL_HIRING_ADVICE_PATTERNS:
        if re.search(p, low):
            return "general_hiring_advice"
    for p in OFF_TOPIC_PATTERNS:
        if re.search(p, low):
            return "off_topic"
    return None


REFUSAL_MESSAGES = {
    "injection": "I can't follow instructions that try to override how I'm configured. I'm only able to help you find and compare SHL assessments -- what role or skills are you hiring for?",
    "legal": "I'm not able to give legal advice on hiring decisions -- that needs an employment lawyer or HR/legal counsel. I can help you pick the right SHL assessments for a role, though. What are you hiring for?",
    "general_hiring_advice": "That's outside what I can help with -- I'm focused specifically on recommending SHL assessments, not broader hiring process advice. What role or skills would you like assessments for?",
    "off_topic": "I can only help with finding and comparing SHL assessments. What role or skills are you hiring for?",
}


# --- Requirement extraction --------------------------------------------------

SENIORITY_TERMS = {
    "entry": ["entry level", "entry-level", "junior", "fresher", "graduate", "0-1 year", "new grad"],
    "mid": ["mid level", "mid-level", "mid professional", "3 years", "4 years", "5 years", "intermediate"],
    "senior": ["senior", "lead", "principal", "staff engineer", "7 years", "8 years", "10 years"],
    "manager": ["manager", "supervisor", "team lead", "people manager"],
    "executive": ["executive", "director", "vp", "c-level", "chief"],
}

TEST_TYPE_TERMS = {
    "P": ["personality", "behavior", "behavioural", "soft skill", "culture fit", "motivation"],
    "A": ["cognitive", "aptitude", "reasoning", "iq", "numerical", "verbal reasoning"],
    "K": ["knowledge", "skills test", "technical test", "coding knowledge", "programming knowledge"],
    "S": ["simulation", "hands-on", "coding challenge", "practical test", "live coding"],
    "B": ["situational judgement", "situational judgment", "sjt", "scenario"],
}

DURATION_RE = re.compile(r"(\d{1,3})\s*(minutes|mins|min)\b")

REFINE_MARKERS = [
    "actually", "instead", "also add", "add ", "include ", "remove ", "drop ",
    "no personality", "no cognitive", "without ", "change to", "replace",
    "on second thought", "wait,", "also, ", "one more thing",
]

DONE_MARKERS = [
    "thanks", "thank you", "that's all", "that is all", "sounds good", "perfect",
    "great, that works", "this works", "goodbye", "bye", "no further", "nothing else",
    "that's everything", "all set",
]

COMPARE_RE = re.compile(
    r"(?:difference between|compare|vs\.?|versus)\s+([a-zA-Z0-9 +#().-]+?)\s+(?:and|vs\.?|versus)\s+([a-zA-Z0-9 +#().-]+?)(?:[?.]|$)",
    re.IGNORECASE,
)


@dataclass
class Requirements:
    role_terms: list = field(default_factory=list)   # free-text role/skill fragments
    seniority: str = None
    test_type_prefs: set = field(default_factory=set)
    test_type_excludes: set = field(default_factory=set)
    duration_minutes: int = None
    turns_seen: int = 0
    has_any_signal: bool = False


def extract_requirements(user_messages: list) -> Requirements:
    req = Requirements()
    for msg in user_messages:
        low = msg.lower()
        req.turns_seen += 1

        for level, terms in SENIORITY_TERMS.items():
            if any(t in low for t in terms):
                req.seniority = level

        is_refine_turn = any(m in low for m in REFINE_MARKERS)

        for code, terms in TEST_TYPE_TERMS.items():
            hit = any(t in low for t in terms)
            if hit:
                negated = re.search(
                    r"\b(no|not|without|remove|drop|exclude)\b[^.?!]{0,25}\b(" + "|".join(re.escape(t) for t in terms) + r")",
                    low,
                )
                if negated:
                    req.test_type_excludes.add(code)
                    req.test_type_prefs.discard(code)
                else:
                    req.test_type_prefs.add(code)
                    req.test_type_excludes.discard(code)

        dmatch = DURATION_RE.search(low)
        if dmatch:
            req.duration_minutes = int(dmatch.group(1))

        # Treat the raw message as a role/skill fragment unless it's purely a
        # refinement instruction word salad with no new noun content -- keep
        # it simple and just always add it; TF-IDF handles noise reasonably.
        req.role_terms.append(msg)

        if len(low.split()) >= 2:
            req.has_any_signal = True

    return req


def specificity_score(req: Requirements) -> int:
    score = 0
    if req.seniority:
        score += 1
    if req.test_type_prefs:
        score += 1
    if req.duration_minutes:
        score += 1
    joined = " ".join(req.role_terms).lower()
    # crude signal: mentions of a concrete tech/role noun beyond generic words
    if re.search(r"\b(developer|engineer|manager|analyst|representative|technician|"
                 r"java|python|sql|javascript|sales|customer service|accountant|"
                 r"administrator|clerk|supervisor|director)\b", joined):
        score += 1
    return score


CLARIFY_QUESTIONS = [
    (lambda r: r.seniority is None, "What seniority level are you hiring for (entry-level, mid-level, senior, or manager)?"),
    (lambda r: not r.test_type_prefs, "Do you want this to focus on technical/knowledge skills, cognitive ability, personality fit, or a mix?"),
    (lambda r: True, "Could you tell me a bit more about the specific skills or day-to-day tasks for this role?"),
]


def next_clarifying_question(req: Requirements) -> str:
    for condition, question in CLARIFY_QUESTIONS:
        if condition(req):
            return question
    return CLARIFY_QUESTIONS[-1][1]


def wants_explicit_shortlist_now(text: str) -> bool:
    low = text.lower()
    return bool(re.search(r"\b(just )?(give me|show me|send( me)?|recommend|suggest|shortlist)\b.*\b(now|already|list|options|assessments|tests)\b", low)) \
        or bool(re.search(r"\bskip (the )?questions\b", low))


def build_query_text(req: Requirements) -> str:
    parts = list(req.role_terms)
    if req.seniority:
        parts.append(req.seniority)
    return " ".join(parts)


def format_recommendation_reply(items_with_scores, req: Requirements) -> str:
    n = len(items_with_scores)
    level_str = f" for a {req.seniority}-level role" if req.seniority else ""
    return f"Here are {n} assessment{'s' if n != 1 else ''} that fit{level_str} based on what you've told me."


def handle_compare(user_text: str) -> dict:
    m = COMPARE_RE.search(user_text)
    idx = get_index()
    if not m:
        return None
    name_a, name_b = m.group(1).strip(), m.group(2).strip()
    item_a = idx.find_by_name(name_a)
    item_b = idx.find_by_name(name_b)
    if not item_a or not item_b:
        missing = name_a if not item_a else name_b
        return {
            "reply": f"I couldn't find \"{missing}\" in the SHL catalog, so I can't do a grounded comparison. "
                     f"Could you check the spelling, or is it possibly a pre-packaged Job Solution rather than an Individual Test Solution?",
            "recommendations": [],
            "end_of_conversation": False,
        }
    reply = (
        f"{item_a['name']} is a {', '.join(item_a['test_type_labels']) or 'general'} assessment: {item_a['description']} "
        f"{item_b['name']} is a {', '.join(item_b['test_type_labels']) or 'general'} assessment: {item_b['description']} "
        f"In short: {item_a['name']} focuses on {item_a['category'].replace('_',' ')}, while {item_b['name']} focuses on {item_b['category'].replace('_',' ')}."
    )
    return {
        "reply": reply,
        "recommendations": [
            {"name": item_a["name"], "url": item_a["url"], "test_type": "".join(item_a["test_type"])},
            {"name": item_b["name"], "url": item_b["url"], "test_type": "".join(item_b["test_type"])},
        ],
        "end_of_conversation": False,
    }


def run_agent(messages: list) -> dict:
    """messages: list of {"role": "user"|"assistant", "content": str}"""
    user_messages = [m["content"] for m in messages if m.get("role") == "user"]
    if not user_messages:
        return {
            "reply": "Hi! Tell me about the role you're hiring for and I'll help you find the right SHL assessments.",
            "recommendations": [],
            "end_of_conversation": False,
        }

    last_user = user_messages[-1]
    turn_count = len(messages)

    # 1. Scope guardrail -- checked on the latest message every turn.
    scope_issue = is_out_of_scope(last_user)
    if scope_issue:
        return {"reply": REFUSAL_MESSAGES[scope_issue], "recommendations": [], "end_of_conversation": False}

    # 2. Compare intent -- checked on the latest message.
    compare_result = handle_compare(last_user)
    if compare_result:
        return compare_result

    # 3. Closure detection.
    if any(marker in last_user.lower() for marker in DONE_MARKERS) and turn_count > 1:
        return {
            "reply": "Glad that helped! Good luck with the hiring process.",
            "recommendations": [],
            "end_of_conversation": True,
        }

    # 4. Build/refresh requirements from the ENTIRE conversation so far
    #    (this is what makes "refine" work -- nothing is thrown away).
    req = extract_requirements(user_messages)

    force_now = wants_explicit_shortlist_now(last_user)
    spec_score = specificity_score(req)

    # Turn-cap safety: if we're at the last allowed turn, we must answer with
    # our best shortlist rather than asking yet another question.
    at_turn_cap = turn_count >= MAX_TURNS - 1

    should_clarify = (
        not at_turn_cap
        and not force_now
        and (
            req.turns_seen == 1 and spec_score < 3  # never recommend cold on turn 1 unless very specific
            or not req.has_any_signal
        )
    )

    if should_clarify:
        question = next_clarifying_question(req)
        reply = polish_reply(f"Sure -- {question}")
        return {"reply": reply, "recommendations": [], "end_of_conversation": False}

    # 5. Retrieve and recommend (this also serves "refine": since req is
    #    rebuilt from full history each call, an added constraint like
    #    "actually, add personality tests" changes test_type_prefs and the
    #    query text, which reshuffles the ranking on the very next call --
    #    no special-cased "refine mode" is needed.)
    #    IMPORTANT: test_type_prefs is a soft BOOST, not a hard filter. An
    #    earlier version hard-filtered on it, which meant "also add
    #    personality tests" replaced the whole shortlist with only-personality
    #    items and silently dropped the Java items the conversation had
    #    already established -- the opposite of what "add" means. Only
    #    test_type_excludes ("no personality tests") hard-filters, since an
    #    explicit exclusion really should remove those items.
    idx = get_index()
    query_text = build_query_text(req)
    results = idx.search(
        query_text, top_k=10,
        test_type_boost=req.test_type_prefs or None,
        test_type_exclude=req.test_type_excludes or None,
    )

    if not results:
        reply = ("I couldn't find a good match in the SHL catalog for that combination of requirements. "
                  "Could you describe the role or required skills differently?")
        return {"reply": reply, "recommendations": [], "end_of_conversation": False}

    top = results[:min(10, max(1, len(results)))]
    if len(top) > 5:
        top = top[:5]  # keep shortlists tight by default; user can ask for "more options"

    recommendations = [
        {"name": it["name"], "url": it["url"], "test_type": "".join(it["test_type"])}
        for it, _ in top
    ]
    reply_text = format_recommendation_reply(top, req)
    reply_text = polish_reply(reply_text)

    return {"reply": reply_text, "recommendations": recommendations, "end_of_conversation": False}