#!/usr/bin/env python
"""P0-5 Step 1: Generate HyDE / SkillDreamer-style hypothetical skill documents
on the strictly unseen Holdout-600 split (100/task x 6 tasks, 100% inside Unseen-4,277).

Fair controlled comparison against our O(1) Structured Functional Profile:
  - Exact same LLM: `glm-5.3-flash`, temp=0.0
  - Exact same 1 LLM call/query budget
  - Exact same Head+Tail query truncation (400 + 1000 chars) so long clinical
    queries (`medcalcbench`) are NOT unfairly crippled!
  - Logs exact per-query latency (ms) and prompt/completion token counts for P1-4.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import requests

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight"
    r"\复现实验\SkillSight复现\third_party\SR-Agents-main"
)
sys.path.insert(0, str(AUD))
from rerank import load_instances


def head_tail(text: str, head: int = 400, tail: int = 1000) -> str:
    if len(text) <= head + tail + 40:
        return text
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


def call_hyde(cfg: dict, question: str) -> Tuple[str, float, int, int]:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})
    sys_p = (
        "You are an AI agent skill authoring assistant. Given a user task query, write a concise "
        "hypothetical reference skill document (120-220 words) that an ideal agent skill repository "
        "would contain to solve this exact task. Include the skill title, purpose, exact formula / "
        "theorem / API functions / data source / step-by-step procedure needed. Write plain markdown, "
        "no preamble."
    )
    usr_p = f"Task query:\n{head_tail(question)}\n\nWrite the hypothetical ideal skill document:"
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "temperature": 0.0,
        "max_tokens": 1000,
    }
    for attempt in range(4):
        t0 = time.time()
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            data = r.json()
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            if not txt:
                raise RuntimeError("Empty content")
            lat_ms = (time.time() - t0) * 1000.0
            usage = data.get("usage") or {}
            ptok = int(usage.get("prompt_tokens", 0))
            ctok = int(usage.get("completion_tokens", 0))
            return txt, lat_ms, ptok, ctok
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    _, qtext = load_instances(SR)
    h600_path = AUD / "holdout600_query_profiles_glm53flash.jsonl"
    qids = []
    for ln in h600_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            qids.append(str(json.loads(ln)["query_id"]))

    out_path = AUD / "p05_holdout600_hyde_docs_glm53flash.jsonl"
    done: Dict[str, dict] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok") and o.get("hyde_doc"):
                    done[str(o["query_id"])] = o

    todo = [q for q in qids if q not in done]
    print(f"[P0-5 HyDE Gen] Holdout-600 total={len(qids)}, cached={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
    cfg = dict(cfg_all["glm"])
    cfg["model"] = "glm-5.3-flash"
    cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
    if not cfg["_resolved_key"]:
        raise RuntimeError("Missing API key (set OPENCODE_KEY env var)")

    lock = threading.Lock()
    ok_c, err_c = 0, 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex, out_path.open("a", encoding="utf-8") as fh:
        futs = {ex.submit(call_hyde, cfg, qtext[q]): q for q in todo}
        for fut in as_completed(futs):
            qid = futs[fut]
            try:
                doc, lat_ms, ptok, ctok = fut.result()
                rec = {
                    "query_id": qid, "ok": True, "hyde_doc": doc,
                    "latency_ms": round(lat_ms, 1), "prompt_tokens": ptok, "completion_tokens": ctok,
                }
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    ok_c += 1
                    if ok_c % 100 == 0 or ok_c == len(todo):
                        print(f"  progress: {ok_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
            except Exception as e:
                with lock:
                    err_c += 1
                    print(f"  [ERR] {qid}: {e}", flush=True)
    print(f"[P0-5 HyDE Gen] Done: ok={ok_c}, err={err_c}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
