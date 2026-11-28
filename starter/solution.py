"""Knowledge system entry point.

The harness loads this module and calls ``build()``. Implementation lives in
``engine.py`` so ingestion, retrieval, and conflict handling stay testable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# The harness puts itself on sys.path before import. Walking upward keeps
# `python starter/solution.py` and local tools working too.
try:
    from contract import Answer, Conflict, Snapshot, Source  # noqa: F401
except ImportError:
    for parent in Path(__file__).resolve().parents:
        harness = parent / "harness"
        if (harness / "contract.py").exists():
            sys.path.insert(0, str(harness))
            break
    from contract import Answer, Conflict, Snapshot, Source  # noqa: F401

try:
    from engine import KnowledgeSystem
except ImportError:
    from starter.engine import KnowledgeSystem


def build() -> KnowledgeSystem:
    return KnowledgeSystem()
