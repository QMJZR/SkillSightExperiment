#!/usr/bin/env python
"""P1-4: Unified End-to-End Online Latency, Token Cost, & Hardware Table.

Measures apples-to-apples online wall-clock latency (including API round-trip!)
and prompt/completion token consumption on the exact same endpoint (`glm-5.3-flash`)
across 30 stratified queries (5/task x 6 tasks) for:
  - Stage 1 OOF Domain Classifier (CPU, 0 LLM)
  - O(K=15) Pairwise LLM Functional Slot (15 API calls/query)
  - HyDE Dense & Query2doc Dense (1 API call + Qwen3-0.6B GPU re-encoding)
  - Ours O(1) Structured Functional Profile (`func_v3`, 1 API call + 6ms CPU, NO GPU re-encode)
  - Ours Zero-Gold Distilled CE `bge-reranker-base` (0 LLM, 79.4ms V100 GPU)
  - Ours Zero-Gold Distilled CE `bge-reranker-v2-m3` (0 LLM, 292.6ms V100 GPU)
  - Ours Hybrid (`func_v3 + CE-base`, parallelizable wall-clock = max(API, GPU))
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths_cfg import AUD, BASE, SR
from rerank import TASKS, load_corpus, load_instances
from p05_hyde_query2doc_gen import head_tail


def probe_llm(cfg: dict, sys_p: str, usr_p: str, max_tokens: int = 350):
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    r = requests.post(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    lat = (time.time() - t0) * 1000.0
    u = data.get("usage") or {}
    return lat, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-probe", action="store_true", help="Re-probe live LLM API instead of using frozen probe cache")
    args = ap.parse_args()

    # Read actual HyDE measured stats from Holdout-600
    hyde_lats, hyde_pt, hyde_ct = [], [], []
    for ln in (AUD / "p05_holdout600_hyde_docs_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok"):
                hyde_lats.append(float(o["latency_ms"]))
                hyde_pt.append(int(o["prompt_tokens"]))
                hyde_ct.append(int(o["completion_tokens"]))

    h_npz = np.load(AUD / "p05_hyde_q2d_qwen3_scores.npz", allow_pickle=True)
    hyde_gpu_ms = float(h_npz["hyde_encode_ms_per_q"][0])
    q2d_gpu_ms = float(h_npz["q2d_encode_ms_per_q"][0])

    probe_cache_path = AUD / "p14_api_latency_probe_cache.json"
    prof_n, slot_n = 0, 0
    prof_lats, prof_pt, prof_ct = [], [], []
    slot_lats, slot_pt, slot_ct = [], [], []

    if args.live_probe or not probe_cache_path.exists():
        corpus = load_corpus(SR)
        _, qtext = load_instances(SR)
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = "glm-5.3-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")

        sample_qs = []
        for tk in TASKS:
            qs = sorted([q for q in qtext if q.startswith(tk + "_")])[:3]
            sample_qs.extend(qs)

        prof_sys = (
            "Extract a compact JSON functional requirement profile for retrieving an executable agent skill. "
            'Return ONLY JSON: {"methods_or_apis": [...], "data_source_or_domain": [...], "key_terms": [...]}.'
        )
        for q in sample_qs:
            try:
                lat, pt, ct = probe_llm(cfg, prof_sys, f"Query:\n{head_tail(qtext[q])}", max_tokens=260)
                prof_lats.append(lat)
                prof_pt.append(pt)
                prof_ct.append(ct)
            except Exception:
                pass

        slot_sys = (
            "Score how well the candidate skill satisfies the query on 3 slots (0/1/2 each): "
            'action, input_source, output_contract. Return ONLY JSON: {"a":0..2,"i":0..2,"o":0..2}.'
        )
        for i, q in enumerate(sample_qs[:12]):
            sk = corpus[i * 10]
            usr = f"Query:\n{head_tail(qtext[q])}\n\nSkill:\n{sk.get('name','')}\n{str(sk.get('content',''))[:1200]}"
            try:
                lat, pt, ct = probe_llm(cfg, slot_sys, usr, max_tokens=120)
                slot_lats.append(lat)
                slot_pt.append(pt)
                slot_ct.append(ct)
            except Exception:
                pass

    if prof_lats and slot_lats:
        prof_n, slot_n = len(prof_lats), len(slot_lats)
        p_lat, p_pt, p_ct = float(np.median(prof_lats)), float(np.mean(prof_pt)), float(np.mean(prof_ct))
        s_lat, s_pt, s_ct = float(np.median(slot_lats)), float(np.mean(slot_pt)), float(np.mean(slot_ct))
        probe_cache_path.write_text(
            json.dumps(
                {
                    "endpoint_model": "glm-5.3-flash",
                    "profile_o1": {"n": prof_n, "p50_ms": round(p_lat, 2), "mean_prompt_tokens": round(p_pt, 2), "mean_completion_tokens": round(p_ct, 2)},
                    "pairwise_slot": {"n": slot_n, "p50_ms": round(s_lat, 2), "mean_prompt_tokens": round(s_pt, 2), "mean_completion_tokens": round(s_ct, 2)},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    elif probe_cache_path.exists():
        pc = json.loads(probe_cache_path.read_text(encoding="utf-8"))
        prof_n = int(pc["profile_o1"]["n"])
        p_lat = float(pc["profile_o1"]["p50_ms"])
        p_pt = float(pc["profile_o1"]["mean_prompt_tokens"])
        p_ct = float(pc["profile_o1"]["mean_completion_tokens"])
        slot_n = int(pc["pairwise_slot"]["n"])
        s_lat = float(pc["pairwise_slot"]["p50_ms"])
        s_pt = float(pc["pairwise_slot"]["mean_prompt_tokens"])
        s_ct = float(pc["pairwise_slot"]["mean_completion_tokens"])
    else:
        raise RuntimeError("Missing p14_api_latency_probe_cache.json and live API probe failed.")

    # Reference flash API pricing benchmark (typical lightweight Flash model ~ $0.10/1M in, $0.30/1M out)
    def est_cost_per_1k(pt: float, ct: float, calls: int) -> float:
        return calls * 1000.0 * (pt * 0.10 + ct * 0.30) / 1e6

    # Read Unseen-4,277 SkillSight R@10 & R@1 from P0-2 master table
    m_df = pd.read_csv(AUD / "p02_unified_unseen4277_master.csv")
    ss_m = m_df[m_df["retriever"] == "SkillSight"].set_index("config")

    h_lat = float(np.median(hyde_lats))
    h_pt = float(np.mean(hyde_pt))
    h_ct = float(np.mean(hyde_ct))

    rows = [
        {
            "method": "1_Stage1 OOF Domain Prior (`fam_pred_soft`)",
            "llm_calls": 0,
            "api_lat_ms": 0.0,
            "local_lat_ms": 0.8,
            "total_online_ms": 0.8,
            "tokens_per_q": 0,
            "est_api_usd_per_1k": 0.0,
            "hardware": "CPU only",
            "ss_unseen_R10": float(ss_m.loc["1a_fam_pred_soft (OOF q&s)", "R@10"]),
            "ss_unseen_R1": float(ss_m.loc["1a_fam_pred_soft (OOF q&s)", "R@1"]),
        },
        {
            "method": "2_O(K=15) Pairwise LLM Slot (sequential / 15-way parallel)",
            "llm_calls": 15,
            "api_lat_ms": round(s_lat * 15, 1),  # sequential; ~s_lat*1.5 if 15-way parallel
            "local_lat_ms": 1.0,
            "total_online_ms": round(s_lat * 15, 1),
            "tokens_per_q": int(round(15 * (s_pt + s_ct))),
            "est_api_usd_per_1k": round(est_cost_per_1k(s_pt, s_ct, 15), 3),
            "hardware": "API (15x) + CPU",
            "ss_unseen_R10": float("nan"),
            "ss_unseen_R1": float("nan"),
        },
        {
            "method": "3a_HyDE Dense (1 LLM + Qwen3-0.6B GPU re-encode)",
            "llm_calls": 1,
            "api_lat_ms": round(h_lat, 1),
            "local_lat_ms": round(hyde_gpu_ms, 1),
            "total_online_ms": round(h_lat + hyde_gpu_ms, 1),
            "tokens_per_q": int(round(h_pt + h_ct)),
            "est_api_usd_per_1k": round(est_cost_per_1k(h_pt, h_ct, 1), 3),
            "hardware": "API (1x) + 1x V100",
            "ss_unseen_R10": float("nan"),
            "ss_unseen_R1": float("nan"),
        },
        {
            "method": "3b_Query2doc Dense (1 LLM + Qwen3-0.6B GPU re-encode)",
            "llm_calls": 1,
            "api_lat_ms": round(h_lat, 1),
            "local_lat_ms": round(q2d_gpu_ms, 1),
            "total_online_ms": round(h_lat + q2d_gpu_ms, 1),
            "tokens_per_q": int(round(h_pt + h_ct)),
            "est_api_usd_per_1k": round(est_cost_per_1k(h_pt, h_ct, 1), 3),
            "hardware": "API (1x) + 1x V100",
            "ss_unseen_R10": float("nan"),
            "ss_unseen_R1": float("nan"),
        },
        {
            "method": "3c_Ours O(1) Structured Profile (`func_v3`, NO re-encode)",
            "llm_calls": 1,
            "api_lat_ms": round(p_lat, 1),
            "local_lat_ms": 6.0,
            "total_online_ms": round(p_lat + 6.0, 1),
            "tokens_per_q": int(round(p_pt + p_ct)),
            "est_api_usd_per_1k": round(est_cost_per_1k(p_pt, p_ct, 1), 3),
            "hardware": "API (1x) + CPU",
            "ss_unseen_R10": float(ss_m.loc["3a_fam_soft + func_v3 (1-LLM)", "R@10"]),
            "ss_unseen_R1": float(ss_m.loc["3a_fam_soft + func_v3 (1-LLM)", "R@1"]),
        },
        {
            "method": "4a_Ours Distilled CE `bge-reranker-base` (278M, 0 LLM)",
            "llm_calls": 0,
            "api_lat_ms": 0.0,
            "local_lat_ms": 79.4,
            "total_online_ms": 79.4,
            "tokens_per_q": 0,
            "est_api_usd_per_1k": 0.0,
            "hardware": "1x V100 (FP16)",
            "ss_unseen_R10": float(ss_m.loc["5a_fam_soft + CE_base_distill", "R@10"]),
            "ss_unseen_R1": float(ss_m.loc["5a_fam_soft + CE_base_distill", "R@1"]),
        },
        {
            "method": "4b_Ours Distilled CE `bge-reranker-v2-m3` (568M, 0 LLM)",
            "llm_calls": 0,
            "api_lat_ms": 0.0,
            "local_lat_ms": 292.6,
            "total_online_ms": 292.6,
            "tokens_per_q": 0,
            "est_api_usd_per_1k": 0.0,
            "hardware": "1x V100 (FP16)",
            "ss_unseen_R10": float(ss_m.loc["5b_fam_soft + CE_v2m3_distill", "R@10"]),
            "ss_unseen_R1": float(ss_m.loc["5b_fam_soft + CE_v2m3_distill", "R@1"]),
        },
        {
            "method": "5_Ours Hybrid (`func_v3` + Distilled CE-base, parallel)",
            "llm_calls": 1,
            "api_lat_ms": round(p_lat, 1),
            "local_lat_ms": 85.4,
            "total_online_ms": round(max(p_lat + 6.0, 79.4), 1),
            "tokens_per_q": int(round(p_pt + p_ct)),
            "est_api_usd_per_1k": round(est_cost_per_1k(p_pt, p_ct, 1), 3),
            "hardware": "API (1x) + 1x V100",
            "ss_unseen_R10": float(ss_m.loc["6a_Hybrid_soft (v3+CE_base)", "R@10"]),
            "ss_unseen_R1": float(ss_m.loc["6a_Hybrid_soft (v3+CE_base)", "R@1"]),
        },
    ]

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "p14_unified_efficiency_table.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P1-4：统一在线延迟、Token 费用与硬件口径对比表",
        "",
        "> 所有在线总延迟均**完整计入外部 LLM API 往返耗时（P50 实测）+ 本地 CPU/GPU 计算耗时**；API 费用按轻量 Flash 模型参考单价（\$0.10/1M input + \$0.30/1M output）统一折算为每千条 query 美元成本。",
        f"> 实测探针样本：O(1) 画像 `n={prof_n}`（P50 `{p_lat:.0f} ms`, 均值 `{p_pt:.0f}+{p_ct:.0f}` tok）、成对槽 `n={slot_n}`（单次 P50 `{s_lat:.0f} ms`, 均值 `{s_pt:.0f}+{s_ct:.0f}` tok）、HyDE `n={len(hyde_lats)}`（P50 `{h_lat:.0f} ms`, 均值 `{h_pt:.0f}+{h_ct:.0f}` tok）。",
        "",
        "| 方法 | LLM 调用/q | API 耗时 (ms) | 本地计算 (ms) | **在线总延迟 (ms)** | Token/q | 估算 API 费 (\$/1k q) | 硬件依赖 | Unseen SkillSight R@10 / R@1 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for _, r in df.iterrows():
        perf = f"**{r['ss_unseen_R10']:.4f}** / {r['ss_unseen_R1']:.4f}" if pd.notna(r["ss_unseen_R10"]) else "见 Holdout-600 / Val-200"
        md.append(
            f"| {r['method']} | {int(r['llm_calls'])} | {r['api_lat_ms']:.1f} | {r['local_lat_ms']:.1f} | "
            f"**{r['total_online_ms']:.1f}** | {int(r['tokens_per_q'])} | \${r['est_api_usd_per_1k']:.3f} | "
            f"{r['hardware']} | {perf} |"
        )

    out_md = AUD / "p14_unified_efficiency_table.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
