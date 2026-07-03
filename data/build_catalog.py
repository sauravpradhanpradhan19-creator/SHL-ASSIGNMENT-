import json
import re

TEST_TYPE_NAMES = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}

CATEGORY_RULES = [
    (r"\b(java|python|javascript|react|node|c\+\+|c#|\.net|sql|html|css|angular|django|"
     r"spring|kafka|hadoop|hbase|hive|spark|kubernetes|docker|aws|azure|android|ios|"
     r"selenium|automata|programming|biztalk|xaml|wcf|wpf|mvvm|mvc|rpa|appdynamics)\b",
     "programming"),
    (r"\b(engineering|biology|chemistry|statistics|biochem)\b", "technical_knowledge"),
    (r"\b(accounts?|payable|receivable|bookkeeping|finance|financial)\b", "finance_accounting"),
    (r"\b(excel|word|powerpoint|office|computer literacy)\b", "office_skills"),
    (r"\b(marketing|human resources|hr\b|sales|customer service|contact center|call center)\b",
     "business_functional"),
    (r"\b(communication|business communications?)\b", "communication"),
]


def guess_category(name, test_types):
    lname = name.lower()
    for pattern, cat in CATEGORY_RULES:
        if re.search(pattern, lname):
            return cat
    if "P" in test_types and len(test_types) == 1:
        return "personality"
    if "A" in test_types and len(test_types) == 1:
        return "cognitive"
    if "S" in test_types and len(test_types) == 1:
        return "simulation"
    if "B" in test_types:
        return "situational_judgement"
    if "E" in test_types:
        return "assessment_exercise"
    return "general_knowledge_skills"


def auto_description(name, test_types):
    type_labels = ", ".join(TEST_TYPE_NAMES.get(t, t) for t in test_types) or "General"
    clean_name = re.sub(r"\s*\(New\)\s*$", "", name).strip()
    if test_types == ["K"]:
        return (f"Multiple-choice knowledge/skills test measuring proficiency in {clean_name}. "
                f"Used to screen candidates on job-relevant technical or functional knowledge.")
    if test_types == ["S"]:
        return (f"Hands-on simulation-based assessment for {clean_name}, evaluating applied, "
                f"job-realistic performance rather than multiple-choice recall.")
    if test_types == ["P"]:
        return (f"Behavioral/personality assessment related to {clean_name}, "
                f"used to evaluate workplace style and fit.")
    if test_types == ["A"]:
        return (f"Cognitive ability assessment related to {clean_name}.")
    return f"SHL assessment covering {clean_name}. Test type(s): {type_labels}."


def main():
    with open("scraped_seed.json") as f:
        scraped = json.load(f)
    with open("knowledge_seed.json") as f:
        knowledge = json.load(f)

    for it in scraped:
        it["source"] = "live_scrape_verified"
    for it in knowledge:
        it["source"] = "knowledge_seed_unverified_url"

    merged = {}
    for it in knowledge + scraped:  # knowledge first so scraped can't overwrite curated descriptions unless newer
        key = it["name"].strip().lower()
        if key in merged:
            # prefer the entry that already has a description
            if not merged[key].get("description") and it.get("description"):
                merged[key] = it
            continue
        merged[key] = it

    catalog = list(merged.values())
    for it in catalog:
        it.setdefault("test_type", [])
        if not it.get("description"):
            it["description"] = auto_description(it["name"], it["test_type"])
        if not it.get("category"):
            it["category"] = guess_category(it["name"], it["test_type"])
        it.setdefault("job_levels", [])
        it.setdefault("languages", [])
        it["test_type_labels"] = [TEST_TYPE_NAMES.get(t, t) for t in it["test_type"]]

    catalog.sort(key=lambda x: x["name"].lower())
    for idx, it in enumerate(catalog):
        it["id"] = f"shl-{idx:04d}"
        # searchable blob used by the retriever
        it["search_text"] = " ".join([
            it["name"], it["description"], it["category"],
            " ".join(it["test_type_labels"]), " ".join(it["job_levels"]),
        ])

    with open("catalog.json", "w") as f:
        json.dump(catalog, f, indent=2)

    print(f"Merged catalog: {len(catalog)} items")
    from collections import Counter
    print("By category:", Counter(it["category"] for it in catalog))
    print("By source:", Counter(it["source"] for it in catalog))


if __name__ == "__main__":
    main()
