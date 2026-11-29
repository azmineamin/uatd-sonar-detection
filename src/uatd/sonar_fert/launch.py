"""Run the official RT-DETR ``tools/train.py`` with Sonar-FERT registered.

    python -m uatd.sonar_fert.launch <rtdetrv2_pytorch dir> <train.py arguments...>

The additions to the official entry point: the Sonar-FERT classes are registered before
the config is built; the COCO ground truth uses faster-coco-eval's COCO class (see below);
and ``torch.load`` defaults to ``weights_only=False`` for the
two trusted files it reads (the official COCO checkpoint and our own resume checkpoints),
because torch >= 2.6 refuses non-tensor entries in them by default.
"""

from __future__ import annotations

import functools
import runpy
import sys
from pathlib import Path

import torch


def main() -> None:
    code_dir = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(code_dir))
    import uatd.sonar_fert.rtdetr_plugin  # noqa: F401 - registers SonarFERT*

    torch.load = functools.partial(torch.load, weights_only=False)

    # RT-DETR's CocoDetection builds its ground truth through torchvision, i.e. with
    # pycocotools' COCO; faster-coco-eval >= 1.7 evaluates against its own drop-in COCO class
    # (it calls COCO.getAnns). Give torchvision that class: same annotations, same API.
    import pycocotools.coco
    from faster_coco_eval import COCO as FasterCOCO

    pycocotools.coco.COCO = FasterCOCO

    sys.argv = [str(code_dir / "tools" / "train.py"), *sys.argv[2:]]
    runpy.run_path(str(code_dir / "tools" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
