#!/usr/bin/env python
"""P4-1 Step 2 (runs on V100 GPU 0/1):
1. Evaluates zero-shot `BAAI/bge-reranker-base` on all Unseen-4,200 Top-20 pairs.
2. Distills `BAAI/bge-reranker-base` on 1,200 zero-gold-label training queries using
   Query-Grouped ListNet (KL-div) + Pointwise BCE loss in FP16 (V100 SM 7.0 safe).
3. Evaluates the distilled Function-Aware Cross-Encoder on all Unseen-4,200 Top-20 pairs
   (zero LLM calls at inference time!) and logs exact GPU latency (ms/query).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def score_pairs(
    model,
    tokenizer,
    pairs: List[dict],
    q_texts: Dict[str, str],
    s_texts: Dict[str, str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 512,
) -> Tuple[np.ndarray, float]:
    model.eval()
    scores = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            qs = [q_texts[p["qid"]] for p in batch]
            ss = [s_texts[str(p["si"])] for p in batch]
            enc = tokenizer(
                qs,
                ss,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with autocast(dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
            scores[i : i + len(batch)] = logits.float().cpu().numpy()
            if (i // batch_size) % 200 == 0 and i > 0:
                elapsed = time.time() - t0
                print(f"    scored {i}/{len(pairs)} ({elapsed:.1f}s)", flush=True)
    elapsed = time.time() - t0
    return scores, elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/skillret/ce_distill/ce_distill_data.json.gz")
    ap.add_argument("--out-dir", default="/root/skillret/ce_distill")
    ap.add_argument("--model-name", default="BAAI/bge-reranker-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--batch-eval", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    print(f"[1/4] Loading distillation package: {args.data}", flush=True)
    with gzip.open(args.data, "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    train_pairs = pkg["train_pairs"]
    eval_pairs = pkg["eval_pairs_all"]
    q_texts = pkg["q_texts"]
    s_texts = pkg["s_texts"]
    n_eval_q = len(pkg["eval_unseen_qids"])
    print(f"      train_pairs={len(train_pairs)}, eval_pairs={len(eval_pairs)} ({n_eval_q} unseen queries)", flush=True)

    print(f"[2/4] Loading model: {args.model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1).to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Zero-shot evaluation
    print("[3/4] Scoring Unseen-4,200 pairs ZERO-SHOT (before distillation)...", flush=True)
    zs_scores, zs_sec = score_pairs(model, tokenizer, eval_pairs, q_texts, s_texts, device, args.batch_eval, args.max_len)
    print(f"      Zero-shot done in {zs_sec:.1f}s ({zs_sec * 1000.0 / n_eval_q:.2f} ms/query)", flush=True)

    # Group training pairs by query for ListNet + BCE distillation
    q_groups: Dict[str, List[dict]] = defaultdict(list)
    for p in train_pairs:
        q_groups[p["qid"]].append(p)
    q_list = sorted(q_groups.keys())
    print(f"[4/4] Distilling on {len(q_list)} queries ({len(train_pairs)} pairs) for {args.epochs} epochs...", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = (len(q_list) * args.epochs) // args.grad_accum + 1
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = GradScaler()

    t_tr0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(q_list)
        ep_loss = 0.0
        optimizer.zero_grad()
        for step, qid in enumerate(q_list, 1):
            grp = q_groups[qid]
            # Cap at 32 candidates per query to keep VRAM safely < 10 GB on V100
            if len(grp) > 32:
                grp = sorted(grp, key=lambda x: -x["y"])[:16] + random.sample(grp, 16)
            qs = [q_texts[qid]] * len(grp)
            ss = [s_texts[str(p["si"])] for p in grp]
            ys = torch.tensor([float(p["y"]) for p in grp], dtype=torch.float32, device=device)

            enc = tokenizer(
                qs,
                ss,
                padding=True,
                truncation=True,
                max_length=args.max_len,
                return_tensors="pt",
            ).to(device)

            with autocast(dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
                loss_bce = F.binary_cross_entropy_with_logits(logits, ys)
                # ListNet KL-divergence with temperature 0.25
                log_p = F.log_softmax(logits / 0.5, dim=0)
                q_tgt = F.softmax(ys / 0.25, dim=0)
                loss_kl = F.kl_div(log_p, q_tgt, reduction="batchmean")
                loss = (loss_bce + 1.5 * loss_kl) / args.grad_accum

            scaler.scale(loss).backward()
            ep_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(q_list):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            if step % 300 == 0 or step == len(q_list):
                print(
                    f"  Epoch {ep}/{args.epochs} step {step}/{len(q_list)} "
                    f"avg_loss={ep_loss/step:.4f} ({time.time()-t_tr0:.1f}s)",
                    flush=True,
                )

    train_sec = time.time() - t_tr0
    print(f"      Distillation finished in {train_sec:.1f}s. Scoring Unseen-4,200 pairs...", flush=True)
    dist_scores, dist_sec = score_pairs(model, tokenizer, eval_pairs, q_texts, s_texts, device, args.batch_eval, args.max_len)
    print(f"      Distilled inference done in {dist_sec:.1f}s ({dist_sec * 1000.0 / n_eval_q:.2f} ms/query)", flush=True)

    out_npz = out_dir / "ce_bge_base_unseen4200_scores.npz"
    np.savez_compressed(
        out_npz,
        qids=np.array([p["qid"] for p in eval_pairs]),
        sis=np.array([p["si"] for p in eval_pairs], dtype=np.int32),
        zs_scores=zs_scores,
        dist_scores=dist_scores,
        zs_ms_per_q=np.array([zs_sec * 1000.0 / n_eval_q], dtype=np.float32),
        dist_ms_per_q=np.array([dist_sec * 1000.0 / n_eval_q], dtype=np.float32),
        train_sec=np.array([train_sec], dtype=np.float32),
    )
    print(f"Saved: {out_npz}", flush=True)


if __name__ == "__main__":
    main()
