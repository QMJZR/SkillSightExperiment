import argparse
import csv
import glob
import json
import os
import sys

REQUIRED = [
    "pair_id",
    "q_block",
    "semantic",
    "q1_operation",
    "q2_object",
    "q3_output",
    "q4_essential",
    "q5_other_skill",
    "functional_status",
    "invalid_reason",
    "needs_multiple_skills",
    "evidence_en",
    "reason_zh",
    "confidence",
    "need_full_text",
    "model_name",
    "prompt_version",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--expected", required=True, help="pilot rich jsonl with pair_id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    with open(args.expected, encoding="utf-8") as fh:
        expected_ids = [json.loads(line)["pair_id"] for line in fh if line.strip()]
    expected_set = set(expected_ids)
    order = {pid: i for i, pid in enumerate(expected_ids)}

    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not files:
        raise SystemExit(f"no files match {args.pattern} in {args.input_dir}")

    rows = []
    fields = None
    for path in files:
        with open(path, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if fields is None:
                fields = reader.fieldnames
                missing_cols = [c for c in REQUIRED if c not in fields]
                if missing_cols:
                    raise SystemExit(f"{path} missing columns: {missing_cols}")
            for r in reader:
                r["source_file"] = os.path.basename(path)
                rows.append(r)

    ids = [r["pair_id"] for r in rows]
    dupes = sorted({x for x in ids if ids.count(x) > 1})
    missing = sorted(expected_set - set(ids))
    extra = sorted(set(ids) - expected_set)

    print(f"files={len(files)} rows={len(rows)} unique={len(set(ids))}")
    print(f"missing={len(missing)} extra={len(extra)} dupes={len(dupes)}")
    if missing[:10]:
        print("missing sample:", missing[:10])
    if extra[:10]:
        print("extra sample:", extra[:10])
    if dupes[:10]:
        print("dupes sample:", dupes[:10])

    rows.sort(key=lambda r: order.get(r["pair_id"], 10**9))
    out_fields = list(fields or REQUIRED) + ["source_file"]
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", args.out)

    if args.strict and (missing or extra or dupes):
        sys.exit(1)


if __name__ == "__main__":
    main()
