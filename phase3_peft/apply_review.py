"""
Apply the manual review of the validation split (handout: "manually verify a validation split").

Open phase3_peft/data/val_review.csv, read each target against its source passage, and fill:
    verified(y/n)     y = correct and grounded, n = drop the example
    corrected_target  optional: a fixed answer (keep the [DocX_ChunkY] citations)

    python -m phase3_peft.apply_review
"""
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def main():
    reviews = {}
    with open(DATA / "val_review.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            reviews[r["id"]] = r
    kept, dropped, fixed, unreviewed = [], 0, 0, 0
    with open(DATA / "val.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            r = reviews.get(ex["id"], {})
            flag = (r.get("verified(y/n)") or "").strip().lower()
            if flag in ("n", "no", "0", "false"):
                dropped += 1
                continue
            if not flag:
                unreviewed += 1
            if (r.get("corrected_target") or "").strip():
                ex["messages"][-1]["content"] = r["corrected_target"].strip()
                fixed += 1
            ex["verified"] = flag in ("y", "yes", "1", "true")
            kept.append(ex)
    with open(DATA / "val_verified.jsonl", "w", encoding="utf-8") as f:
        for ex in kept:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} | dropped {dropped} | corrected {fixed} | NOT yet reviewed {unreviewed}")
    if unreviewed:
        print("Warning: some validation rows have no verdict yet - review them before reporting results.")
    print(f"-> {DATA / 'val_verified.jsonl'} (train_qlora.py uses it automatically when present)")


if __name__ == "__main__":
    main()
