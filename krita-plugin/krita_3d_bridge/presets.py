# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-model workspace preset persistence (outside pykrita so plugin updates preserve presets)."""

import hashlib
import json
import os
from typing import Any, Dict, Optional


def get_presets_dir() -> str:
    """Return user-local preset storage directory outside the Krita plugin install folder."""
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return os.path.join(local_app, "krita_3d_preview", "presets")
    return os.path.join(os.path.expanduser("~"), ".krita_3d_preview", "presets")


def preset_path_for_model(model_path: str, presets_dir: Optional[str] = None) -> str:
    """Compute deterministic JSON preset path from normalized absolute model path."""
    norm = os.path.normcase(os.path.abspath(model_path))
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
    base_dir = presets_dir if presets_dir is not None else get_presets_dir()
    return os.path.join(base_dir, f"{digest}.json")


def save_model_preset(
    model_path: str, data: Dict[str, Any], presets_dir: Optional[str] = None
) -> str:
    """Atomically write model preset dictionary to JSON and return its path."""
    path = preset_path_for_model(model_path, presets_dir=presets_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=True)
    os.replace(tmp_path, path)
    return path


def load_model_preset(
    model_path: str, presets_dir: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Load saved JSON preset dictionary for model_path, or None if missing/corrupt."""
    path = preset_path_for_model(model_path, presets_dir=presets_dir)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            parsed = json.load(fh)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def delete_model_preset(
    model_path: str, presets_dir: Optional[str] = None
) -> bool:
    """Delete saved preset for model_path if present; return True if removed."""
    path = preset_path_for_model(model_path, presets_dir=presets_dir)
    if not os.path.isfile(path):
        return False
    try:
        os.remove(path)
        return True
    except OSError:
        return False
