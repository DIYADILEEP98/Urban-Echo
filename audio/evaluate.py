"""Score exported held-out clip predictions without importing the recorder."""
import argparse
import csv
import json

LABELS = ("Busy street", "Construction", "Park")


def evaluate(rows):
    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    seen = set()
    for line, row in enumerate(rows, 2):
        clip = (row.get("clip_id") or "").strip()
        actual, predicted = row.get("actual"), row.get("predicted")
        if not clip or clip in seen:
            raise ValueError(f"Row {line}: missing or duplicate clip_id")
        if actual not in LABELS or predicted not in LABELS:
            raise ValueError(f"Row {line}: expected labels from {LABELS}")
        seen.add(clip)
        matrix[actual][predicted] += 1
    if not seen:
        raise ValueError("No labelled clips")
    correct = sum(matrix[c][c] for c in LABELS)
    per_class = {}
    for c in LABELS:
        hits = matrix[c][c]
        support = sum(matrix[c].values())
        calls = sum(matrix[k][c] for k in LABELS)
        per_class[c] = {
            "support": support,
            "precision": hits / calls if calls else None,
            "recall": hits / support if support else None,
        }
    return {"clips": len(seen), "correct": correct, "accuracy": correct / len(seen),
            "per_class": per_class, "actual_by_predicted": matrix}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv_file")
    args = cli.parse_args()
    with open(args.csv_file, encoding="utf-8-sig", newline="") as data:
        print(json.dumps(evaluate(csv.DictReader(data)), indent=2))
