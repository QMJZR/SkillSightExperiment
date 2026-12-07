import argparse
import csv
import json
from collections import defaultdict


TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]
PREFERRED = {
    "theoremqa": "fail",
    "logicbench": "fail",
    "toolqa": "fail",
    "medcalcbench": "success",
    "champ": "success",
    "bigcodebench": "fail",
}


def read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out-sheet", required=True)
    ap.add_argument("--out-key", required=True)
    ap.add_argument("--out-selection", required=True)
    args = ap.parse_args()

    sample = [r for r in read_csv(args.sample) if r["split"] == "pilot"]
    key_rows = read_csv(args.key)
    sheet_rows = read_csv(args.sheet)

    qid_to_block = {r["query_id"]: r["q_block"] for r in key_rows}
    sheet_by_block = defaultdict(list)
    for r in sheet_rows:
        sheet_by_block[r["q_block"]].append(r)
    key_by_block = defaultdict(list)
    for r in key_rows:
        key_by_block[r["q_block"]].append(r)

    selected_sheet = []
    selected_key = []
    selection = []
    for task in TASKS:
        preferred = PREFERRED[task]
        candidates = [r for r in sample if r["task"] == task and r["stratum"] == preferred]
        if not candidates:
            candidates = [r for r in sample if r["task"] == task]
        if not candidates:
            raise SystemExit(f"no pilot sample for task {task}")
        chosen = sorted(candidates, key=lambda r: r["query_id"])[0]
        qblock = qid_to_block[chosen["query_id"]]
        selected_sheet.extend(sheet_by_block[qblock])
        selected_key.extend(key_by_block[qblock])
        selection.append(
            {
                "task": task,
                "query_id": chosen["query_id"],
                "q_block": qblock,
                "stratum": chosen["stratum"],
                "gold_rank_dense": chosen["gold_rank_dense"],
            }
        )

    write_csv(args.out_sheet, selected_sheet, list(sheet_rows[0].keys()))
    write_csv(args.out_key, selected_key, list(key_rows[0].keys()))
    with open(args.out_selection, "w", encoding="utf-8") as fh:
        json.dump(selection, fh, ensure_ascii=False, indent=2)

    print(f"selected {len(selected_sheet)} pairs from {len(selection)} queries")
    for item in selection:
        print(item)


if __name__ == "__main__":
    main()
