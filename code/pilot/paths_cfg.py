#!/usr/bin/env python
"""Centralized portable path configuration for all audit and evaluation scripts.

Automatically locates workspace directories relative to this file, and allows
overriding external benchmark roots via environment variables (`SRA_BENCH_ROOT`).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
AUD = BASE / "outputs" / "audit_20261123"
EXT = BASE / "outputs" / "external_toolret"
LBL = BASE / "标注"
LAB105 = LBL / "validation_uncandidate_105_labeled.xlsx"

_DEFAULT_SR = (
    BASE.parent
    / "agent"
    / "skill"
    / "Skill Retrieval + SkillSight"
    / "复现实验"
    / "SkillSight复现"
    / "third_party"
    / "SR-Agents-main"
)
SR = Path(os.environ.get("SRA_BENCH_ROOT", str(_DEFAULT_SR)))
