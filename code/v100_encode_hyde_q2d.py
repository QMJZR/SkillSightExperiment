#!/usr/bin/env python
"""P0-5 Step 2 (runs on V100 GPU 1, ~25s):
Encodes Holdout-600 HyDE hypothetical skill docs AND Query2doc (query + hyde_doc)
using the EXACT SAME `Qwen3-Embedding-0.6B` (FP16, mem-efficient SDPA) and computes:
  1. Full-corpus Top-100 cosine retrieval against cached `/root/skillret/cache/all_Qwen3-Embedding-0.6B_8192.npy`
  2. Exact cosine similarity against every candidate in Dense Top-100 and SkillSight Top-100
     so we can evaluate both full retrieval AND Top-100 reranking fairly!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

WORK = Path("/root/skillret/p05_hyde")
MODEL_DIR = "/root/skillret/models/Qwen3-Embedding-0.6B"
CORPUS_EMB_PATH = "/root/skillret/cache/all_Qwen3-Embedding-0.6B_8192.npy"


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def encode_list(tokenizer, model, texts, max_len=1024, batch_size=32, label="texts"):
    t0 = time.time()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
            ).to(model.device)
            out = model(**enc)
            emb = last_token_pool(out.last_hidden_state, enc["attention_mask"])
            emb = F.normalize(emb.float(), p=2, dim=1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
            if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(texts):
                print(f"  [{label}] {min(i+batch_size, len(texts))}/{len(texts)} ({time.time()-t0:.1f}s)", flush=True)
    return np.vstack(chunks), (time.time() - t0)


def main():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    pkg = json.loads((WORK / "p05_hyde_inputs.json").read_text(encoding="utf-8"))
    qids = pkg["qids"]
    hyde_docs = pkg["hyde_docs"]
    q2d_texts = pkg["q2d_texts"]
    dense_idx = np.array(pkg["dense_idx"], dtype=np.int32)
    ss_idx = np.array(pkg["ss_idx"], dtype=np.int32)

    print(f"[P0-5 V100] Loaded {len(qids)} Holdout-600 queries; loading corpus emb...", flush=True)
    c_emb = np.load(CORPUS_EMB_PATH).astype(np.float32)
    # Ensure L2-normalized
    norms = np.linalg.norm(c_emb, axis=1, keepdims=True)
    c_emb = c_emb / np.maximum(norms, 1e-8)
    print(f"  corpus_emb shape={c_emb.shape}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left")
    model = AutoModel.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()

    # Format with Qwen3-Embedding instruction style matching SRA-Bench query encoding
    # Also encode raw HyDE doc (document-to-document space, classic HyDE!) AND query-instructed Query2doc
    hyde_emb, hyde_sec = encode_list(tokenizer, model, hyde_docs, max_len=512, batch_size=32, label="HyDE_doc")
    q2d_prompted = [
        f"Instruct: Given a task query, retrieve relevant skills that help solve the task.\nQuery: {t}"
        for t in q2d_texts
    ]
    q2d_emb, q2d_sec = encode_list(tokenizer, model, q2d_prompted, max_len=1024, batch_size=16, label="Query2doc")

    c_t = torch.from_numpy(c_emb).cuda()

    def score_all(q_emb: np.ndarray):
        q_t = torch.from_numpy(q_emb).cuda()
        sim = (q_t @ c_t.T).cpu().numpy().astype(np.float32)  # (600, 26262)
        top_vals, top_idx = torch.topk(q_t @ c_t.T, k=100, dim=1)
        row_ar = np.arange(len(qids))[:, None]
        sim_dense_top100 = sim[row_ar, dense_idx]
        sim_ss_top100 = sim[row_ar, ss_idx]
        return (
            top_idx.cpu().numpy().astype(np.int32),
            top_vals.cpu().numpy().astype(np.float32),
            sim_dense_top100,
            sim_ss_top100,
        )

    h_top_i, h_top_s, h_den_s, h_ss_s = score_all(hyde_emb)
    q_top_i, q_top_s, q_den_s, q_ss_s = score_all(q2d_emb)

    np.savez_compressed(
        WORK / "p05_hyde_q2d_qwen3_scores.npz",
        qids=np.array(qids),
        hyde_top100_idx=h_top_i,
        hyde_top100_scores=h_top_s,
        hyde_on_dense100=h_den_s,
        hyde_on_ss100=h_ss_s,
        q2d_top100_idx=q_top_i,
        q2d_top100_scores=q_top_s,
        q2d_on_dense100=q_den_s,
        q2d_on_ss100=q_ss_s,
        hyde_encode_ms_per_q=np.array([hyde_sec * 1000.0 / len(qids)]),
        q2d_encode_ms_per_q=np.array([q2d_sec * 1000.0 / len(qids)]),
    )
    print(f"[P0-5 V100] DONE! HyDE={hyde_sec*1000/len(qids):.1f} ms/q, Q2D={q2d_sec*1000/len(qids):.1f} ms/q", flush=True)


if __name__ == "__main__":
    main()
