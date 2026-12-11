#!/usr/bin/env python
"""P1-2 (runs on V100 GPU 1):
1. Multi-seed robustness of Zero-Gold Functional Distillation (`BAAI/bge-reranker-base`):
   runs seed=100 and seed=2026 (joining existing seed=42 -> 3 independent seeds!)
   on the EXACT same 1,123 zero-gold training queries, skipping redundant zero-shot pass.
2. Gold-Supervised Upper Bound (`BAAI/bge-reranker-base`, seed=42):
   trains on the EXACT same 1,123 queries & 33,129 pairs using binary Gold labels
   (y_gold in {0, 1}) with identical architecture, LR, epochs, and ListNet + BCE loss,
   quantifying what fraction of the supervised upper bound our zero-gold distillation recovers!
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
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def score_pairs(model, tokenizer, pairs, q_texts, s_texts, device, batch_size=128, max_length=512):
    model.eval()
    scores = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            qs = [q_texts[p["qid"]] for p in batch]
            ss = [s_texts[str(p["si"])] for p in batch]
            enc = tokenizer(qs, ss, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            with autocast(dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
            scores[i : i + len(batch)] = logits.float().cpu().numpy()
    return scores, time.time() - t0


def train_and_eval(
    run_tag: str,
    seed: int,
    supervised_gold: bool,
    pkg: dict,
    gold_map: Dict[str, Set[int]],
    out_dir: Path,
    model_name: str = "BAAI/bge-reranker-base",
    epochs: int = 3,
    lr: float = 2e-5,
    grad_accum: int = 4,
    max_len: int = 512,
) -> None:
    out_npz = out_dir / f"ce_bge_base_{run_tag}_scores.npz"
    if out_npz.exists():
        print(f"[SKIP] {out_npz} already exists.", flush=True)
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pairs = pkg["train_pairs"]
    eval_pairs = pkg["eval_pairs_all"]
    q_texts = pkg["q_texts"]
    s_texts = pkg["s_texts"]
    n_eval_q = len(pkg["eval_unseen_qids"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device)

    q_groups: Dict[str, List[dict]] = defaultdict(list)
    for p in train_pairs:
        q_groups[p["qid"]].append(p)
    q_list = sorted(q_groups.keys())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(q_list) * epochs) // grad_accum + 1
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = GradScaler()

    print(f"\n[{run_tag}] seed={seed}, supervised_gold={supervised_gold}, queries={len(q_list)}, epochs={epochs}", flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(q_list)
        ep_loss = 0.0
        optimizer.zero_grad()
        for step, qid in enumerate(q_list, 1):
            grp = q_groups[qid]
            gset = gold_map.get(qid, set())
            if supervised_gold:
                # Ensure gold positives are always kept if capped at 32
                pos = [p for p in grp if p["si"] in gset]
                neg = [p for p in grp if p["si"] not in gset]
                if len(grp) > 32:
                    grp = pos + random.sample(neg, max(0, 32 - len(pos)))
                y_vals = [1.0 if p["si"] in gset else 0.0 for p in grp]
            else:
                if len(grp) > 32:
                    grp = sorted(grp, key=lambda x: -x["y"])[:16] + random.sample(grp, 16)
                y_vals = [float(p["y"]) for p in grp]

            qs = [q_texts[qid]] * len(grp)
            ss = [s_texts[str(p["si"])] for p in grp]
            ys = torch.tensor(y_vals, dtype=torch.float32, device=device)

            enc = tokenizer(qs, ss, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with autocast(dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
                loss_bce = F.binary_cross_entropy_with_logits(logits, ys)
                if supervised_gold:
                    # Standard listwise CE over gold positives if any exist in group
                    if ys.sum() > 0:
                        q_tgt = ys / ys.sum()
                        log_p = F.log_softmax(logits, dim=0)
                        loss_list = -(q_tgt * log_p).sum()
                    else:
                        loss_list = torch.tensor(0.0, device=device)
                    loss = (loss_bce + 1.5 * loss_list) / grad_accum
                else:
                    log_p = F.log_softmax(logits / 0.5, dim=0)
                    q_tgt = F.softmax(ys / 0.25, dim=0)
                    loss_kl = F.kl_div(log_p, q_tgt, reduction="batchmean")
                    loss = (loss_bce + 1.5 * loss_kl) / grad_accum

            scaler.scale(loss).backward()
            ep_loss += loss.item() * grad_accum
            if step % grad_accum == 0 or step == len(q_list):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            if step % 400 == 0 or step == len(q_list):
                print(f"  [{run_tag}] ep {ep}/{epochs} step {step}/{len(q_list)} loss={ep_loss/step:.4f} ({time.time()-t0:.1f}s)", flush=True)

    train_sec = time.time() - t0
    dist_scores, infer_sec = score_pairs(model, tokenizer, eval_pairs, q_texts, s_texts, device, 128, max_len)
    np.savez_compressed(
        out_npz,
        qids=np.array([p["qid"] for p in eval_pairs]),
        sis=np.array([p["si"] for p in eval_pairs], dtype=np.int32),
        dist_scores=dist_scores,
        train_sec=np.array([train_sec]),
        infer_sec=np.array([infer_sec]),
        seed=np.array([seed]),
    )
    print(f"  [{run_tag}] SAVED {out_npz} (train={train_sec:.1f}s, infer={infer_sec*1000/n_eval_q:.1f} ms/q)", flush=True)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    out_dir = Path("/root/skillret/ce_distill")
    with gzip.open(out_dir / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    raw_gm = json.loads((out_dir / "train1123_gold_map.json").read_text(encoding="utf-8"))
    gold_map = {k: set(v) for k, v in raw_gm.items()}

    train_and_eval("seed100", seed=100, supervised_gold=False, pkg=pkg, gold_map=gold_map, out_dir=out_dir)
    train_and_eval("seed2026", seed=2026, supervised_gold=False, pkg=pkg, gold_map=gold_map, out_dir=out_dir)
    train_and_eval("goldsup", seed=42, supervised_gold=True, pkg=pkg, gold_map=gold_map, out_dir=out_dir)
    print("\nALL P1-2 RUNS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
