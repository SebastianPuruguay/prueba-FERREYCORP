from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MODELADO_DIR = SCRIPT_DIR.parent
REPO_ROOT = MODELADO_DIR.parent
DATA_DIR = MODELADO_DIR / "data"
FIGURES_DIR = MODELADO_DIR / "graficos"
RESULTS_DIR = MODELADO_DIR / "resultados"


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_repo_root_on_path() -> None:
    repo_root = str(REPO_ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
