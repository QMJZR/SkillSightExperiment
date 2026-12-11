#!/usr/bin/env python
"""P5-1b Step 2 (runs on V100 GPU 0/1):
1. Scores ToolRet 1,252 Top-20 pairs with ZERO-SHOT `BAAI/bge-reranker-base`.
2. Distills `BAAI/bge-reranker-base` on SRA-Bench 1,123 zero-gold training queries
   (identical to P4-1, saving checkpoint to `/root/skillret/ce_distill/ckpt_bge_base_func`).
3. Evaluates ZERO-SHOT CROSS-BENCHMARK TRANSFER of the SRA-Bench distilled model
   directly onto ToolRet 1,252 Top-20 pairs (0 ToolRet training samples, 0 LLM calls!).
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


def score_toolret(model, tokenizer, pairs, q_texts, t_texts, device, batch_size=128, max_length=512) -> Tuple[np.ndarray, float]:
    model.eval()
    scores = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            qs = [q_texts[p["qid"]] for p in batch]
            ts = [t_texts[p["tid"]] for p in batch]
            enc = tokenizer(qs, ts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            with autocast(dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
            scores[i : i + len(batch)] = logits.float().cpu().numpy()
    return scores, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sra-data", default="/root/skillret/ce_distill/ce_distill_data.json.gz")
    ap.add_argument("--toolret-data", default="/root/skillret/ce_distill/toolret_ce_eval_pairs.json.gz")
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

    with gzip.open(args.toolret_data, "rt", encoding="utf-8") as fh:
        tr_pkg = json.load(fh)
    tr_pairs = tr_pkg["pairs"]
    tr_q = tr_pkg["q_texts"]
    tr_t = tr_pkg["t_texts"]
    print(f"[1/4] ToolRet transfer pairs={len(tr_pairs)}, queries={len(tr_q)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1).to(device)

    print("[2/4] Scoring ToolRet ZERO-SHOT (pre-distillation bge-reranker-base)...", flush=True)
    zs_scores, zs_sec = score_toolret(model, tokenizer, tr_pairs, tr_q, tr_t, device, args.batch_eval, args.max_len)
    print(f"      Zero-shot ToolRet done in {zs_sec:.1f}s ({zs_sec*1000.0/len(tr_q):.2f} ms/query)", flush=True)

    ckpt_dir = Path(args.out_dir) / "ckpt_bge_base_func"
    if (ckpt_dir / "config.json").exists():
        print(f"[3/4] Loading existing distilled checkpoint: {ckpt_dir}", flush=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).to(device)
    else:
        with gzip.open(args.sra_data, "rt", encoding="utf-8") as fh:
            sra_pkg = json.load(fh)
        q_groups: Dict[str, List[dict]] = defaultdict(list)
        for p in sra_pkg["train_pairs"]:
            q_groups[p["qid"]].append(p)
        q_list = sorted(q_groups.keys())
        sra_q = sra_pkg["q_texts"]
        sra_s = sra_pkg["s_texts"]
        print(f"[3/4] Distilling on SRA-Bench {len(q_list)} queries for {args.epochs} epochs...", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = (len(q_list) * args.epochs) // args.grad_accum + 1
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
        scaler = GradScaler()
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            random.shuffle(q_list)
            ep_loss = 0.0
            optimizer.zero_grad()
            for step, qid in enumerate(q_list, 1):
                grp = q_groups[qid]
                if len(grp) > 32:
                    grp = sorted(grp, key=lambda x: -x["y"])[:16] + random.sample(grp, 16)
                qs = [sra_q[qid]] * len(grp)
                ss = [sra_s[str(p["si"])] for p in grp]
                ys = torch.tensor([float(p["y"]) for p in grp], dtype=torch.float32, device=device)
                enc = tokenizer(qs, ss, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
                with autocast(dtype=torch.float16):
                    logits = model(**enc).logits.squeeze(-1)
                    loss_bce = F.binary_cross_entropy_with_logits(logits, ys)
                    loss_kl = F.kl_div(F.log_softmax(logits / 0.5, dim=0), F.softmax(ys / 0.25, dim=0), reduction="batchmean")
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
                if step % 400 == 0 or step == len(q_list):
                    print(f"  Epoch {ep}/{args.epochs} step {step}/{len(q_list)} loss={ep_loss/step:.4f} ({time.time()-t0:.1f}s)", flush=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        print(f"      Saved checkpoint to {ckpt_dir}", flush=True)

    print("[4/4] Scoring ToolRet with SRA-Distilled model (zero-shot cross-benchmark transfer)...", flush=True)
    dist_scores, dist_sec = score_toolret(model, tokenizer, tr_pairs, tr_q, tr_t, device, args.batch_eval, args.max_len)
    print(f"      Transferred inference done in {dist_sec:.1f}s ({dist_sec*1000.0/len(tr_q):.2f} ms/query)", flush=True)

    out_npz = Path(args.out_dir) / "toolret_ce_transfer_scores.npz"
    np.savez_compressed(
        out_npz,
        qids=np.array([p["qid"] for p in tr_pairs]),
        tids=np.array([p["tid"] for p in tr_pairs]),
        zs_scores=zs_scores,
        dist_scores=dist_scores,
        zs_ms_per_q=np.array([zs_sec * 1000.0 / len(tr_q)], dtype=np.float32),
        dist_ms_per_q=np.array([dist_sec * 1000.0 / len(tr_q)], dtype=np.float32),
    )
    print(f"Saved: {out_npz}", flush=True)


if __name__ == "__main__":
    main()
