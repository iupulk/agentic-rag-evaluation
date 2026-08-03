"""
inspect_golden.py — validate and summarise the golden test set.

Run:  python eval/inspect_golden.py
Purpose: confirm the JSON parses, every item has the required fields, ids are
unique, and show the spread by category / difficulty / source document. A test
set is an experimental instrument; check it before trusting any number it produces.
"""
import json
from collections import Counter
from pathlib import Path

GOLDEN_PATH = Path(__file__).parent / "golden_set.json"
REQUIRED = {"id", "category", "difficulty", "question", "reference_answer", "source_doc"}


def main():
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    items = data["items"]
    declared_categories = set(data["categories"].keys())

    print(f"Loaded {len(items)} questions from {GOLDEN_PATH.name}\n")

    # --- integrity checks ---
    problems = []
    ids = [it["id"] for it in items]
    dup_ids = [i for i, c in Counter(ids).items() if c > 1]
    if dup_ids:
        problems.append(f"Duplicate ids: {dup_ids}")

    for it in items:
        missing = REQUIRED - it.keys()
        if missing:
            problems.append(f"{it.get('id', '??')}: missing fields {missing}")
        if it.get("category") not in declared_categories:
            problems.append(f"{it.get('id')}: category '{it.get('category')}' not declared")
        if not str(it.get("reference_answer", "")).strip():
            problems.append(f"{it.get('id')}: empty reference_answer")

    if problems:
        print("INTEGRITY PROBLEMS:")
        for p in problems:
            print("  -", p)
    else:
        print("Integrity: OK (unique ids, required fields present, categories valid)\n")

    # --- spread ---
    def show(title, counter):
        print(title)
        for k, v in sorted(counter.items(), key=lambda x: -x[1]):
            bar = "#" * v
            print(f"  {k:<12} {v:>2}  {bar}")
        print()

    show("By category:",   Counter(it["category"] for it in items))
    show("By difficulty:", Counter(it["difficulty"] for it in items))
    show("By source doc:", Counter(it["source_doc"] for it in items))


if __name__ == "__main__":
    main()
