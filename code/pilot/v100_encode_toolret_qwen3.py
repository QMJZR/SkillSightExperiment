#!/usr/bin/env python
"""Encode ToolRet (1,252 queries + 3,794 code tools + 37,292 web tools) using
Qwen3-Embedding-0.6B on V100 (FP16, mem-efficient SDPA, GPU 1), and export
Top-100 cosine retrieval results for Regime A (Clean 3,794) and Regime B (Polluted 41,086).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

WORK = Path("/root/skillret/toolret_ext")
MODEL_DIR = "/root/skillret/models/Qwen3-Embedding-0.6B"

QUERY_FILES = {
    "gorilla_huggingface": "q_gorilla_hf.parquet",
    "gorilla_pytorch": "q_gorilla_pytorch.parquet",
    "gorilla_tensor": "q_gorilla_tensor.parquet",
    "craft_Math_algebra": "q_craft_math.parquet",
    "craft_Tabmwp": "q_craft_tabmwp.parquet",
    "craft_Vqa": "q_craft_vqa.parquet",
}


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def encode_list(tokenizer, model, texts, max_len=512, batch_size=64, label="texts"):
    t0 = time.time()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(model.device)
            out = model(**enc)
            emb = last_token_pool(out.last_hidden_state, enc["attention_mask"])
            emb = F.normalize(emb.float(), p=2, dim=1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
            if (i // batch_size + 1) % 50 == 0 or i + batch_size >= len(texts):
                print(f"  [{label}] {min(i+batch_size, len(texts))}/{len(texts)} ({time.time()-t0:.1f}s)", flush=True)
    return np.vstack(chunks)


def topk_gpu(q_emb: np.ndarray, d_emb: np.ndarray, top_k: int = 100):
    qt = torch.from_numpy(q_emb).cuda()
    dt = torch.from_numpy(d_emb).cuda()
    sim = qt @ dt.T
    vals, idxs = torch.topk(sim, k=top_k, dim=1)
    return idxs.cpu().numpy().astype(np.int32), vals.cpu().numpy().astype(np.float32)


def main():
    # V100 SM 7.0 safe SDPA & FP16 settings
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    print("Loading Qwen3-Embedding-0.6B in FP16 on V100...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left")
    model = AutoModel.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
    ).cuda().eval()

    qids, tasks, qtexts = [], [], []
    for fam, fname in QUERY_FILES.items():
        df = pd.read_parquet(WORK / fname)
        for idx_i, row in df.iterrows():
            lbls = json.loads(row["labels"]) if isinstance(row["labels"], str) else row["labels"]
            gs = [x["id"] for x in lbls if isinstance(x, dict) and x.get("id")]
            if not gs:
                continue
            qids.append(f"{fam}__{row['id']}_{idx_i}")
            tasks.append(fam)
            qtexts.append(f"Instruct: Retrieve relevant tools for the user query.\nQuery: {str(row['query'])[:1000]}")

    tc = pd.read_parquet(WORK / "tools_code.parquet")
    tw = pd.read_parquet(WORK / "tools_web.parquet")
    code_docs = [str(x)[:1500] for x in tc["documentation"].tolist()]
    web_docs = [str(x)[:1500] for x in tw["documentation"].tolist()]

    q_emb = encode_list(tokenizer, model, qtexts, max_len=256, batch_size=64, label="queries")
    c_emb = encode_list(tokenizer, model, code_docs, max_len=384, batch_size=64, label="code_3794")
    w_emb = encode_list(tokenizer, model, web_docs, max_len=384, batch_size=64, label="web_37292")

    idx_a, sc_a = topk_gpu(q_emb, c_emb, top_k=100)
    np.savez_compressed(
        WORK / "toolret_qwen3_regimeA_top100.npz",
        indices=idx_a, scores=sc_a, query_ids=np.array(qids), tasks=np.array(tasks),
    )

    all_emb = np.vstack([c_emb, w_emb])
    idx_b, sc_b = topk_gpu(q_emb, all_emb, top_k=100)
    np.savez_compressed(
        WORK / "toolret_qwen3_regimeB_top100.npz",
        indices=idx_b, scores=sc_b, query_ids=np.array(qids), tasks=np.array(tasks),
    )
    print("DONE! Saved Regime A & Regime B Qwen3-Embedding-0.6B Top-100 npz.", flush=True)


if __name__ == "__main__":
    main()
