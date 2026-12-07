import argparse
import csv
import json
import re
import zipfile
from pathlib import Path


STOP = set(
    "the a an and or but if then else when while of to in on for from by with without as at is are was were be been being "
    "this that these those it its into about over under can could would should may might will shall must you your we our "
    "they their he she his her them i me my mine there here which who whom whose what why how where also using use used "
    "does do did not all any each other such than then so".split()
)
BOOST = ("formula", "equation", "step", "input", "output", "when", "usage", "example", "method", "calculation", "algorithm", "code")


def split_sections(text: str):
    pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.M)
    matches = list(pattern.finditer(text))
    if not matches:
        return [("Body", text.strip())]
    sections = []
    if matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            sections.append(("Intro", pre))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        title = m.group(2).strip()
        body = text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def score_section(title: str, body: str, q_tokens: set) -> float:
    low = (title + "\n" + body).lower()
    hits = sum(1 for t in q_tokens if len(t) >= 3 and t in low)
    boost = 2.0 if any(k in title.lower() for k in BOOST) else 0.0
    return hits + boost


def build_evidence(full: str, query: str, max_chars: int = 6000):
    if len(full) <= max_chars:
        return full, [], False
    sections = split_sections(full)
    headings = [t for t, _ in sections][:40]
    q_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOP and len(t) >= 2}
    ranked = sorted(
        ((score_section(t, b, q_tokens), i, t, b) for i, (t, b) in enumerate(sections)),
        key=lambda x: (-x[0], x[1]),
    )
    picked = []
    seen = set()
    for _, i, t, b in ranked[:5]:
        if i in seen:
            continue
        seen.add(i)
        picked.append((i, t, b))
    # always include intro and a formula/step section if they exist and were not picked
    for i, (t, b) in enumerate(sections):
        if i not in seen and (i == 0 or any(k in t.lower() for k in BOOST)):
            picked.append((i, t, b))
            seen.add(i)
        if len(picked) >= 6:
            break
    picked.sort(key=lambda x: x[0])

    chunks = []
    used = 0
    for _, t, b in picked:
        head = f"## {t}\n"
        room = max_chars - used - len(head)
        if room <= 200:
            break
        body = b[:room]
        chunks.append(head + body)
        used += len(head) + len(body)
        if used >= max_chars:
            break
    return "\n\n".join(chunks), headings, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="calibration_30.jsonl / annotation_pilot.jsonl / ...")
    ap.add_argument("--key", required=True, help="annotation_*_key.csv with pair_id and skill_id")
    ap.add_argument("--corpus-zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chars", type=int, default=6000)
    args = ap.parse_args()

    with open(args.key, encoding="utf-8") as fh:
        key = {r["pair_id"]: r for r in csv.DictReader(fh)}
    with zipfile.ZipFile(args.corpus_zip) as z:
        corpus = json.loads(z.read("corpus.json").decode("utf-8"))
    by_id = {str(s["skill_id"]): s for s in corpus}

    out_rows = []
    with open(args.pairs, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r["pair_id"]
            sid = key[pid]["skill_id"]
            s = by_id[sid]
            full = "\n".join(str(s.get(k) or "") for k in ("name", "description", "content"))
            evidence, headings, truncated = build_evidence(full, r["query"], args.max_chars)
            out_rows.append(
                {
                    "pair_id": pid,
                    "q_block": r.get("q_block", key[pid].get("q_block", "")),
                    "query": r["query"],
                    "reference_answer": r.get("reference_answer", ""),
                    "skill_name": s.get("name", ""),
                    "skill_description": s.get("description", ""),
                    "skill_evidence": evidence,
                    "section_headings": headings,
                    "content_chars": len(full),
                    "content_truncated": "yes" if truncated else "no",
                }
            )

    with open(args.out, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    sizes = [len(r["skill_evidence"]) for r in out_rows]
    print(f"wrote {args.out} rows={len(out_rows)}")
    print("evidence chars min/median/max", min(sizes), sorted(sizes)[len(sizes) // 2], max(sizes))
    print("truncated", sum(1 for r in out_rows if r["content_truncated"] == "yes"))


if __name__ == "__main__":
    main()
