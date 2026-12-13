#!/usr/bin/env python
"""P8 V100 GPU 1 Batch Script (FP16, offline cached HF weights):
1. A1 (100% real CE logit coverage on SRA-Bench under fam_pred_soft & fam_inductive):
   Scores all missing Top-20 pairs with:
     - `BAAI/bge-reranker-base` (Zero-Shot)
     - `/root/skillret/ce_distill/ckpt_bge_base_func` (SRA Zero-Gold Distilled)
     - `BAAI/bge-reranker-v2-m3` (Zero-Shot)
2. B3a (100% real CE logit coverage on ToolRet 1,252 under fam_pred_soft):
   Scores all missing ToolRet Top-20 pairs with Zero-Shot `bge-reranker-base`
   and SRA-Distilled `ckpt_bge_base_func`.
3. B3b (ToolRet In-Domain Zero-Gold Distillation on Stratified 50/50 Split):
   Distills `BAAI/bge-reranker-base` strictly on `ToolRet-Train-626` (ZERO Gold labels!)
   for 3 epochs (ListNet KL + BCE, FP16) and scores `ToolRet-Unseen-626` across
   both Regime A (Clean) and Regime B (90.8% Web-Polluted).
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


def score_pair_list(
    model,
    tokenizer,
    pairs: List[dict],
    q_texts: Dict[str, str],
    item_texts: Dict[str, str],
    item_key: str,
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 512,
) -> Tuple[np.ndarray, float]:
    if not pairs:
        return np.zeros(0, dtype=np.float32), 0.0
    model.eval()
    scores = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            qs = [q_texts[str(p["qid"])] for p in batch]
            ss = [item_texts[str(p[item_key])] for p in batch]
            enc = tokenizer(
                qs, ss, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            with autocast(dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
            scores[i : i + len(batch)] = logits.float().cpu().numpy()
    return scores, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sra-miss", default="/root/skillret/ce_distill/p8_missing_ce_pairs.json.gz")
    ap.add_argument("--tr-pkg", default="/root/skillret/ce_distill/p8_toolret_indomain_pkg.json.gz")
    ap.add_argument("--ckpt-sra-base", default="/root/skillret/ce_distill/ckpt_bge_base_func")
    ap.add_argument("--out-dir", default="/root/skillret/ce_distill")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P8 V100] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load packages ----
    with gzip.open(args.sra_miss, "rt", encoding="utf-8") as fh:
        sra_pkg = json.load(fh)
    sra_pairs = sra_pkg["pairs"]
    print(f"[1/4] Loaded SRA missing CE pairs: {len(sra_pairs)}", flush=True)

    with gzip.open(args.tr_pkg, "rt", encoding="utf-8") as fh:
        tr_pkg = json.load(fh)
    tr_miss = tr_pkg["missing_transfer_pairs"]
    tr_train = tr_pkg["train_pairs"]
    tr_eval = tr_pkg["eval_unseen_pairs"]
    print(f"[1/4] Loaded ToolRet pkg: miss_transfer={len(tr_miss)}, train_pairs={len(tr_train)}, eval_unseen={len(tr_eval)}", flush=True)

    # ---- 1. Zero-shot bge-reranker-base on SRA missing + ToolRet missing + ToolRet eval_unseen ----
    print("[2/4] Scoring with zero-shot BAAI/bge-reranker-base...", flush=True)
    tok_base = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
    mod_base_zs = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base", num_labels=1).to(device)

    sra_base_zs, t1 = score_pair_list(mod_base_zs, tok_base, sra_pairs, sra_pkg["q_texts"], sra_pkg["s_texts"], "si", device, 128, 512)
    tr_miss_zs, t2 = score_pair_list(mod_base_zs, tok_base, tr_miss, tr_pkg["q_texts"], tr_pkg["t_texts"], "tid", device, 128, 512)
    tr_eval_zs, t3 = score_pair_list(mod_base_zs, tok_base, tr_eval, tr_pkg["q_texts"], tr_pkg["t_texts"], "tid", device, 128, 512)
    print(f"      bge-base ZS done: SRA={t1:.1f}s, TR_miss={t2:.1f}s, TR_eval={t3:.1f}s", flush=True)
    del mod_base_zs
    torch.cuda.empty_cache()

    # ---- 2. SRA-Distilled ckpt_bge_base_func on SRA missing + ToolRet missing + ToolRet eval_unseen ----
    print("[2/4] Scoring with SRA-distilled ckpt_bge_base_func...", flush=True)
    tok_sra = AutoTokenizer.from_pretrained(args.ckpt_sra_base)
    mod_sra = AutoModelForSequenceClassification.from_pretrained(args.ckpt_sra_base, num_labels=1).to(device)

    sra_base_dist, t4 = score_pair_list(mod_sra, tok_sra, sra_pairs, sra_pkg["q_texts"], sra_pkg["s_texts"], "si", device, 128, 512)
    tr_miss_sra, t5 = score_pair_list(mod_sra, tok_sra, tr_miss, tr_pkg["q_texts"], tr_pkg["t_texts"], "tid", device, 128, 512)
    tr_eval_sra, t6 = score_pair_list(mod_sra, tok_sra, tr_eval, tr_pkg["q_texts"], tr_pkg["t_texts"], "tid", device, 128, 512)
    print(f"      ckpt_bge_base_func done: SRA={t4:.1f}s, TR_miss={t5:.1f}s, TR_eval={t6:.1f}s", flush=True)
    del mod_sra
    torch.cuda.empty_cache()

    # ---- 3. Zero-shot bge-reranker-v2-m3 on SRA missing ----
    print("[3/4] Scoring SRA missing pairs with zero-shot BAAI/bge-reranker-v2-m3...", flush=True)
    tok_m3 = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
    mod_m3_zs = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-v2-m3", num_labels=1).to(device)
    sra_m3_zs, t7 = score_pair_list(mod_m3_zs, tok_m3, sra_pairs, sra_pkg["q_texts"], sra_pkg["s_texts"], "si", device, 96, 768)
    print(f"      bge-v2-m3 ZS done in {t7:.1f}s", flush=True)
    del mod_m3_zs, tok_m3
    torch.cuda.empty_cache()

    np.savez_compressed(
        out_dir / "p8_sra_missing_ce_scores.npz",
        qids=np.array([p["qid"] for p in sra_pairs]),
        sis=np.array([p["si"] for p in sra_pairs], dtype=np.int32),
        base_zs_scores=sra_base_zs,
        base_dist_scores=sra_base_dist,
        m3_zs_scores=sra_m3_zs,
    )
    print(f"      Saved {out_dir / 'p8_sra_missing_ce_scores.npz'}", flush=True)

    # ---- 4. ToolRet In-Domain Zero-Gold Distillation (Train-626 -> Unseen-626) ----
    print(f"[4/4] Distilling ToolRet In-Domain Zero-Gold bge-reranker-base ({len(tr_pkg['train_qids'])} queries, {args.epochs} epochs)...", flush=True)
    model_tr = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base", num_labels=1).to(device)
    q_groups: Dict[str, List[dict]] = defaultdict(list)
    for p in tr_train:
        q_groups[str(p["qid"])].append(p)
    q_list = sorted(q_groups.keys())

    optimizer = torch.optim.AdamW(model_tr.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = (len(q_list) * args.epochs) // args.grad_accum + 1
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = GradScaler()

    t_tr0 = time.time()
    for ep in range(1, args.epochs + 1):
        model_tr.train()
        random.shuffle(q_list)
        ep_loss = 0.0
        optimizer.zero_grad()
        for step, qid in enumerate(q_list, 1):
            grp = q_groups[qid]
            if len(grp) > 24:
                grp = sorted(grp, key=lambda x: -x["y"])[:12] + random.sample(grp, 12)
            qs = [tr_pkg["q_texts"][qid]] * len(grp)
            ts = [tr_pkg["t_texts"][str(p["tid"])] for p in grp]
            ys = torch.tensor([float(p["y"]) for p in grp], dtype=torch.float32, device=device)

            enc = tok_base(qs, ts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with autocast(dtype=torch.float16):
                logits = model_tr(**enc).logits.squeeze(-1)
                loss_bce = F.binary_cross_entropy_with_logits(logits, ys)
                loss_kl = F.kl_div(
                    F.log_softmax(logits / 0.5, dim=0),
                    F.softmax(ys / 0.25, dim=0),
                    reduction="batchmean",
                )
                loss = (loss_bce + 1.5 * loss_kl) / args.grad_accum

            scaler.scale(loss).backward()
            ep_loss += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(q_list):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model_tr.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        print(f"      Epoch {ep}/{args.epochs} avg_loss={ep_loss/len(q_list):.4f} ({time.time()-t_tr0:.1f}s)", flush=True)

    train_sec = time.time() - t_tr0
    tr_eval_indomain, eval_sec = score_pair_list(model_tr, tok_base, tr_eval, tr_pkg["q_texts"], tr_pkg["t_texts"], "tid", device, 128, 512)
    n_unseen = max(len(tr_pkg["unseen_qids"]), 1)
    print(f"      ToolRet In-Domain Zero-Gold Distillation done! train={train_sec:.1f}s, eval={eval_sec:.1f}s ({eval_sec*1000/n_unseen:.2f} ms/q)", flush=True)

    np.savez_compressed(
        out_dir / "p8_toolret_indomain_scores.npz",
        miss_qids=np.array([p["qid"] for p in tr_miss]),
        miss_tids=np.array([p["tid"] for p in tr_miss]),
        miss_zs_scores=tr_miss_zs,
        miss_sra_scores=tr_miss_sra,
        eval_qids=np.array([p["qid"] for p in tr_eval]),
        eval_tids=np.array([p["tid"] for p in tr_eval]),
        eval_zs_scores=tr_eval_zs,
        eval_sra_scores=tr_eval_sra,
        eval_indomain_scores=tr_eval_indomain,
        train_sec=np.array([train_sec], dtype=np.float32),
        eval_ms_per_q=np.array([eval_sec * 1000.0 / n_unseen], dtype=np.float32),
    )
    print(f"      Saved {out_dir / 'p8_toolret_indomain_scores.npz'}", flush=True)
    print("[P8 V100] ALL BATCH TASKS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
