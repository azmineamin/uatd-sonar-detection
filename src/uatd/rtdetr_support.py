"""Shared helpers for Sonar-FERT (ICPR 2026) on the official RT-DETR code.

The official repo (``lyuwenyu/RT-DETR``) is cloned at a pinned commit and used unmodified;
its ``rtdetrv2_pytorch`` folder also runs RT-DETR v1 configs. Sonar-FERT's modules live in
``uatd.sonar_fert`` and are registered at start-up by ``uatd.sonar_fert.launch``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

RTDETR_REPO = "https://github.com/lyuwenyu/RT-DETR.git"
RTDETR_COMMIT = "df2a96c8c3a098567a1149bf0248da6efe6d495d"  # 2026-10-09
RTDETR_SUBDIR = "rtdetrv2_pytorch"
DEFAULT_RTDETR_DIR = Path("third_party/RT-DETR")

# Official COCO checkpoint of RT-DETR-R18 (v1; rtdetrv2_pytorch/configs/rtdetr/readme.md).
# The paper: "The backbone of the proposed Sonar-FERT is initialized using COCO pre-trained
# weights." Every RT-DETR-R18 layer that Sonar-FERT keeps is loaded from it.
PRETRAINED_URL = (
    "https://github.com/lyuwenyu/storage/releases/download/v0.1/"
    "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
)

# --smoke: 2 short epochs, batch 2, no workers (checks the whole loop, incl. resume files)
SMOKE_OVERRIDES = {
    "epoches": 2,
    "checkpoint_freq": 1,
    "print_freq": 1,
    "ema": {"warmups": 5},
    "lr_warmup_scheduler": {"warmup_duration": 5},
    "train_dataloader": {"total_batch_size": 2, "num_workers": 0},
    "val_dataloader": {"total_batch_size": 2, "num_workers": 0},
}


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def ensure_rtdetr(repo_dir: Path = DEFAULT_RTDETR_DIR) -> Path:
    """Clone the official repo at the pinned commit (once), check it is unmodified, and
    return the ``rtdetrv2_pytorch`` directory."""
    repo_dir = repo_dir.resolve()
    if not (repo_dir / RTDETR_SUBDIR / "tools" / "train.py").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", RTDETR_REPO, str(repo_dir)], check=True)
    if _git("rev-parse", "HEAD", cwd=repo_dir) != RTDETR_COMMIT:
        _git("fetch", "-q", "origin", cwd=repo_dir)
        _git("checkout", "-q", RTDETR_COMMIT, cwd=repo_dir)
    if _git("status", "--porcelain", "--untracked-files=no", cwd=repo_dir):
        raise RuntimeError(f"{repo_dir} has local modifications; RT-DETR must be used unmodified")
    return repo_dir / RTDETR_SUBDIR


def ensure_pretrained(dest_dir: Path) -> Path:
    dest = dest_dir / PRETRAINED_URL.rsplit("/", 1)[1]
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(PRETRAINED_URL, tmp)  # noqa: S310 - fixed https URL
    tmp.replace(dest)
    return dest


def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def render_config(template: Path, code_dir: Path, data: Path, out: Path, smoke: bool,
                  overrides: dict | None = None) -> dict:  # fmt: skip
    """Fill ${RTDETR}/${DATA}/${OUT} with absolute POSIX paths; apply smoke/overrides."""
    text = template.read_text(encoding="utf-8")
    for key, path in (("RTDETR", code_dir), ("DATA", data), ("OUT", out)):
        text = text.replace("${" + key + "}", Path(path).resolve().as_posix())
    cfg = yaml.safe_load(text)
    if smoke:
        _merge(cfg, SMOKE_OVERRIDES)
    if overrides:
        _merge(cfg, overrides)
    return cfg


def write_config(cfg: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def epochs_logged(run_dir: Path) -> list[int]:
    """Epochs RT-DETR finished (one JSON line per epoch in log.txt)."""
    log = run_dir / "log.txt"
    if not log.exists():
        return []
    return [
        int(json.loads(line)["epoch"])
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("{")
    ]


def import_rtdetr(code_dir: Path):
    """Put the official code on sys.path, register Sonar-FERT, return ``YAMLConfig``."""
    p = str(code_dir.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    from src.core import YAMLConfig  # type: ignore[import-not-found]

    import uatd.sonar_fert.rtdetr_plugin  # noqa: F401 - registers the model classes

    return YAMLConfig
