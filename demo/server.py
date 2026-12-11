#!/usr/bin/env python
"""Lightweight zero-dependency Web Server for the SkillSight-Rerank Thesis Demo.

Run:
    python demo/server.py --port 8765
Then open http://127.0.0.1:8765 in your browser.
"""
from __future__ import annotations

import argparse
import json
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

DEMO_DIR = Path(__file__).resolve().parent
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def load_data() -> dict:
    p = DEMO_DIR / "demo_data.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run `python demo/build_demo_data.py` first.")
    return json.loads(p.read_text(encoding="utf-8"))


DATA = load_data()
MINI_CORPUS = DATA["mini_corpus"]
MINI_TOKS = [set(TOKEN_RE.findall((s["name"] + " " + s["description"]).lower())) for s in MINI_CORPUS]


def sandbox_search(query: str, target_family: str, w_fam: float, w_func: float):
    q_low = query.lower()
    q_toks = [t for t in TOKEN_RE.findall(q_low) if len(t) > 1]
    q_set = set(q_toks)
    scored = []
    for s, stoks in zip(MINI_CORPUS, MINI_TOKS):
        overlap = len(q_set & stoks) / max(len(q_set), 1)
        exact_bonus = 0.35 if any(t in s["name"].lower() for t in q_toks if len(t) >= 4) else 0.0
        s_base = min(1.0, overlap + exact_bonus)
        fam_hit = 1.0 if (target_family != "auto" and s["oof_family"] == target_family) else (0.0 if s["oof_family"] == "web" else 0.5)
        # Functional signature match: method/formula tokens in name + description
        func_hit = sum(1.0 for t in q_toks if len(t) >= 4 and t in (s["name"] + " " + s["description"]).lower()) / max(sum(1 for t in q_toks if len(t) >= 4), 1)
        s_total = s_base + w_fam * fam_hit + w_func * func_hit
        scored.append({
            **s,
            "s_base": round(s_base, 4),
            "family_oof": round(fam_hit, 2),
            "func_score": round(func_hit, 4),
            "s_total": round(s_total, 4),
        })
    base_top = sorted(scored, key=lambda x: -x["s_base"])[:6]
    rerank_top = sorted(scored, key=lambda x: -x["s_total"])[:6]
    return {"base_top": base_top, "rerank_top": rerank_top, "extracted_terms": [t for t in q_toks if len(t) >= 4][:10]}


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DEMO_DIR), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/cases":
            payload = json.dumps({"cases": DATA["cases"]}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if parsed.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/sandbox":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            res = sandbox_search(
                str(body.get("query", "")),
                str(body.get("family", "auto")),
                float(body.get("w_fam", 1.0)),
                float(body.get("w_func", 0.5)),
            )
            payload = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"SkillSight-Rerank Demo running at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
