#!/usr/bin/env python
"""Download ToolRet-Tools (code & web) and ToolRet-Queries (code sub-benchmarks) from HuggingFace."""
from pathlib import Path
import pandas as pd
import requests

OUT = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\external_toolret")
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "tools_code.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Tools/resolve/main/code/tools-00000-of-00001.parquet",
    "tools_web.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Tools/resolve/main/web/tools-00000-of-00001.parquet",
    "q_gorilla_pytorch.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Queries/resolve/main/gorilla-pytorch/queries-00000-of-00001.parquet",
    "q_gorilla_tensor.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Queries/resolve/main/gorilla-tensor/queries-00000-of-00001.parquet",
    "q_gorilla_hf.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Queries/resolve/main/gorilla-huggingface/queries-00000-of-00001.parquet",
    "q_craft_math.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Queries/resolve/main/craft-math-algebra/queries-00000-of-00001.parquet",
    "q_craft_tabmwp.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Queries/resolve/main/craft-tabmwp/queries-00000-of-00001.parquet",
    "q_craft_vqa.parquet": "https://huggingface.co/datasets/mangopy/ToolRet-Queries/resolve/main/craft-vqa/queries-00000-of-00001.parquet",
}

for fname, url in FILES.items():
    dest = OUT / fname
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {fname} ({dest.stat().st_size:,} B)")
        continue
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f"  downloaded: {fname} ({dest.stat().st_size:,} B)")

print("\n=== Inspection ===")
tc = pd.read_parquet(OUT / "tools_code.parquet")
tw = pd.read_parquet(OUT / "tools_web.parquet")
print(f"tools_code: {len(tc)} cols={list(tc.columns)} sample_ids={tc['id'].head(5).tolist()}")
print(f"tools_web : {len(tw)} cols={list(tw.columns)} sample_ids={tw['id'].head(5).tolist()}")
code_id_set = set(tc["id"].astype(str))

for fname in sorted(FILES):
    if not fname.startswith("q_"):
        continue
    qdf = pd.read_parquet(OUT / fname)
    print(f"{fname:28s}: n={len(qdf):4d} cols={list(qdf.columns)} sample_label={str(qdf['labels'].iloc[0])[:120]}")
