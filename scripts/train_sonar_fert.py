"""Train Sonar-FERT (ICPR 2026) on the fixed UATD split, resumably.

    python scripts/train_sonar_fert.py --data data/processed --seed 0 --time-budget-hours 10.5

Runs the official RT-DETR ``tools/train.py`` (repo pinned in ``uatd.rtdetr_support``) with the
Sonar-FERT classes registered (``uatd.sonar_fert.launch``) and
``configs/sonar_fert/uatd_sonar_fert_r18.yml``. Run directory ``<runs-dir>/<exp>/``
(default ``runs/sonar_fert/<variant>_s<seed>``).

``--variant`` selects the paper's ablation rows (Table 3): ``full`` (FMD-LKA + EGA, the
Sonar-FERT model), ``fmd`` (FMD-LKA only), ``baseline`` (plain RT-DETR-R18).

Checkpointing / resume:
* RT-DETR writes ``last.pth`` after every epoch (model, EMA, optimizer, LR schedulers,
  AMP scaler, epoch), ``checkpointNNNN.pth`` every ``checkpoint_freq`` epochs, and
  ``best.pth`` when val AP (EMA weights) improves.
* Re-running the same command resumes from the newest loadable checkpoint (``-r``).
* Before resuming, ``best.pth`` is copied to ``best_s<k>.pth``: RT-DETR forgets its "best so
  far" on resume, so a later, worse epoch could overwrite it. ``scripts/predict_sonar_fert.py``
  scores all of them on val and keeps the best.
* ``--time-budget-hours`` stops training before a Kaggle session ends.
* ``status.json``: ``running`` / ``interrupted`` / ``done`` / ``failed``. A ``done`` run is never
  retrained or overwritten (CLAUDE.md rule 7).

Selection uses val only; test1/test2 are never seen during training (rule 3).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from uatd.rtdetr_support import (
    DEFAULT_RTDETR_DIR,
    RTDETR_COMMIT,
    ensure_pretrained,
    ensure_rtdetr,
    epochs_logged,
    render_config,
    write_config,
)
from uatd.runinfo import env_info, git_info, now, write_json

VARIANTS = {
    "full": {"use_fmd_lka": True, "use_ega": True},
    "fmd": {"use_fmd_lka": True, "use_ega": False},
    "baseline": {"use_fmd_lka": False, "use_ega": False},
}


def find_resume_checkpoint(out: Path) -> Path | None:
    """Newest checkpoint that loads (a kill mid-save can corrupt last.pth)."""
    import torch

    def epoch_of(p: Path) -> int:
        m = re.search(r"checkpoint(\d+)\.pth$", p.name)
        return int(m.group(1)) if m else -1

    candidates = [out / "last.pth"] + sorted(
        out.glob("checkpoint[0-9]*.pth"), key=epoch_of, reverse=True
    )
    for p in candidates:
        if not p.exists():
            continue
        try:
            state = torch.load(p, map_location="cpu", weights_only=False)
            if "last_epoch" in state and "optimizer" in state:
                return p
        except Exception as exc:  # noqa: BLE001 - any load failure means "unusable"
            print(f"[resume] {p.name} is not loadable ({exc!r}); trying an older one")
    return None


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument(
        "--config", type=Path, default=Path("configs/sonar_fert/uatd_sonar_fert_r18.yml")
    )
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    ap.add_argument("--rtdetr-dir", type=Path, default=DEFAULT_RTDETR_DIR)
    ap.add_argument("--pretrained", type=Path, help="default: download the official COCO ckpt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true", help="AMP is on by default (T4 budget)")
    ap.add_argument("--time-budget-hours", type=float, help="stop cleanly after this long")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/sonar_fert"))
    ap.add_argument("--exp", help="run name (default <variant>_s<seed>)")
    ap.add_argument("--smoke", action="store_true", help="2 short epochs, batch 2")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exp = args.exp or f"{args.variant}_s{args.seed}" + ("_smoke" if args.smoke else "")
    out = (args.runs_dir / exp).resolve()
    status_path = out / "status.json"

    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("state") == "done":
            print(f"[train] {out} is already done; not retraining. Use a new --exp to train again.")
            return 0

    out.mkdir(parents=True, exist_ok=True)
    code_dir = ensure_rtdetr(args.rtdetr_dir)
    switches = VARIANTS[args.variant]
    cfg = render_config(
        args.config, code_dir, args.data, out, args.smoke,
        {"SonarFERTEncoder": {"use_fmd_lka": switches["use_fmd_lka"]},
         "SonarFERTDecoder": {"use_ega": switches["use_ega"]}},
    )  # fmt: skip
    cfg_path = out / "config.yml"
    write_config(cfg, cfg_path)

    sessions_path = out / "sessions.json"
    sessions = (
        json.loads(sessions_path.read_text(encoding="utf-8")) if sessions_path.exists() else []
    )
    resume = find_resume_checkpoint(out)
    if resume is not None:
        if (out / "best.pth").exists():
            shutil.copy2(out / "best.pth", out / f"best_s{len(sessions)}.pth")
        init = ["-r", str(resume)]
    else:
        pretrained = args.pretrained or ensure_pretrained(args.rtdetr_dir.resolve() / "weights")
        init = ["-t", str(Path(pretrained).resolve())]

    cmd = [sys.executable, "-m", "uatd.sonar_fert.launch", str(code_dir), "-c", str(cfg_path),
           "--seed", str(args.seed), "-d", args.device, *init]  # fmt: skip
    if not args.no_amp:
        cmd.append("--use-amp")

    config_json = out / "run_config.json"
    if not config_json.exists():
        write_json(
            config_json,
            {
                "pipeline": "Sonar-FERT (Sun & Lian, ICPR 2026), re-implemented on RT-DETR-R18",
                "variant": args.variant,
                "switches": switches,
                "rtdetr_repo_commit": RTDETR_COMMIT,
                "template": str(args.config),
                "resolved_config": cfg,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "command": cmd,
                "git": git_info(),
                "env": env_info(),
                "created": now(),
            },
        )
    session = {"start": now(), "resume_from": str(resume) if resume else None,
               "command": cmd, "git": git_info(), "env": env_info()}  # fmt: skip
    sessions.append(session)
    write_json(sessions_path, sessions)
    print(f"[train] run dir {out}")
    print(f"[train] resume from {resume}" if resume else f"[train] fine-tune from {init[1]}")
    print("$", " ".join(cmd), flush=True)

    write_json(status_path, {"state": "running", "updated": now()})
    t0 = time.time()
    budget_hit = threading.Event()
    with (out / "train_stdout.log").open("a", encoding="utf-8") as log:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            cmd, cwd=code_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            bufsize=1, encoding="utf-8", errors="replace", env=env,
        )  # fmt: skip

        def stop() -> None:
            print(f"\n[train] time budget of {args.time_budget_hours} h reached; stopping")
            budget_hit.set()
            kill_tree(proc)

        timer = None
        if args.time_budget_hours:
            timer = threading.Timer(args.time_budget_hours * 3600, stop)
            timer.daemon = True
            timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            rc = proc.wait()
        except KeyboardInterrupt:
            kill_tree(proc)
            rc = proc.wait()
            budget_hit.set()
        finally:
            if timer is not None:
                timer.cancel()

    hours = (time.time() - t0) / 3600
    total = int(cfg["epoches"])
    logged = epochs_logged(out)
    if rc == 0 and logged and max(logged) == total - 1:
        session.update(end=now(), hours=hours, result="finished", epochs_done=len(set(logged)))
        write_json(sessions_path, sessions)
        write_json(status_path, {"state": "done", "updated": now()})
        print(f"[train] done ({total} epochs). Next: scripts/predict_sonar_fert.py --run {out}")
        return 0
    if budget_hit.is_set():
        session.update(end=now(), hours=hours, result="interrupted")
        write_json(sessions_path, sessions)
        write_json(status_path, {"state": "interrupted", "updated": now()})
        print("[train] stopped by time budget; re-run the same command to resume")
        return 0
    session.update(end=now(), hours=hours, result="failed", returncode=rc)
    write_json(sessions_path, sessions)
    write_json(status_path, {"state": "failed", "updated": now(), "returncode": rc})
    print(f"[train] RT-DETR exited with code {rc}; see {out / 'train_stdout.log'}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
