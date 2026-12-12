"""Export SkillSight top-N indices/scores in the same layout as dense_top100.npz."""
import argparse
import json
from pathlib import Path

import numpy as np

from repo.data import collect_queries, load_instances, skill_text
from repo.utils import model_tag, stable_hash
from repo.retriever import SkillSightRetriever
from repo.text_model import load_or_build_text_model
from repo.constants import MAX_TOKENS_PER_DOC, LEXICAL_BETA

TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--text-model-cache", required=True)
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--candidate-k", type=int, default=300)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(args.repo_root)
    corpus = json.loads((repo_root / "data" / "bench" / "corpus" / "corpus.json").read_text(encoding="utf-8"))
    skill_ids = [str(s["skill_id"]) for s in corpus]
    doc_texts = [skill_text(s) for s in corpus]

    tag = model_tag(args.model_path)
    docs = np.load(Path(args.cache_dir) / f"all_{tag}_{args.max_seq_length}.npy").astype(np.float32)
    if docs.shape[0] != len(corpus):
        raise SystemExit(f"doc cache mismatch: {docs.shape[0]} != {len(corpus)}")

    tm_tag = f"all_{stable_hash(skill_ids)}"
    stats, basis = load_or_build_text_model(
        doc_texts=doc_texts,
        doc_embeddings=docs,
        cache_dir=Path(args.text_model_cache),
        cache_tag=tm_tag,
        max_tokens_per_doc=MAX_TOKENS_PER_DOC,
    )
    print(f"[export] text model {tm_tag} loaded", flush=True)

    retriever = SkillSightRetriever(
        doc_texts=doc_texts,
        doc_embeddings=docs,
        skill_ids=skill_ids,
        candidate_k=args.candidate_k,
        score_batch=64,
        prebuilt_text_model=(stats, basis),
        lexical_beta=LEXICAL_BETA,
    )

    all_idx, all_scores, all_qids, all_tasks, all_gold = [], [], [], [], []
    instances_dir = repo_root / "data" / "bench" / "instances"

    for task in TASKS:
        instances = load_instances(instances_dir / f"{task}.json")
        examples = collect_queries(task, instances)
        qpath = Path(args.cache_dir) / f"{task}_query_{tag}_{args.max_seq_length}.npy"
        q = np.load(qpath).astype(np.float32)
        if q.shape[0] != len(examples):
            raise SystemExit(f"query cache mismatch {task}: {q.shape[0]} != {len(examples)}")

        print(f"[export] {task}: {len(examples)} queries", flush=True)
        res = retriever.score(
            query_texts=[ex.query for ex in examples],
            query_embeddings=q,
            final_k=args.top_n,
            variants=["skillsight"],
        )["skillsight"]

        all_idx.append(res.top_indices)
        all_scores.append(res.top_scores.astype(np.float32))
        for row, ex in enumerate(examples):
            inst = instances[ex.instance_index]
            all_qids.append(str(inst.get("instance_id", f"{task}_{row}")))
            all_tasks.append(task)
            gold = set(ex.gold_ids)
            ranks = [r + 1 for r, sid in enumerate([skill_ids[j] for j in res.top_indices[row]]) if sid in gold]
            all_gold.append(min(ranks) if ranks else -1)

    idx = np.vstack(all_idx)
    scores = np.vstack(all_scores)
    out_path = out_dir / f"skillsight_top{args.top_n}.npz"
    np.savez(
        out_path,
        indices=idx,
        scores=scores,
        query_ids=np.array(all_qids),
        tasks=np.array(all_tasks),
        gold_ranks=np.array(all_gold, dtype=np.int32),
    )
    print(f"saved {out_path} indices={idx.shape} scores={scores.shape}", flush=True)


if __name__ == "__main__":
    main()
