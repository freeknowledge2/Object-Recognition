"""Full-state checkpointing for resumable training (Kaggle sessions can be interrupted)."""
from __future__ import annotations
import os, random, subprocess, hashlib
from pathlib import Path
import numpy as np, torch


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


def rng_state():
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        try: torch.cuda.set_rng_state_all(s["cuda"])
        except Exception: pass


def save(path, *, model, optimizer, scheduler, scaler, epoch, global_step, best, cfg, history, extra=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    m = model.module if hasattr(model, "module") else model
    state = {"model": m.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict() if scheduler else None,
             "scaler": scaler.state_dict() if scaler else None, "epoch": epoch, "global_step": global_step,
             "best": best, "config": cfg, "history": history, "rng": rng_state(), "git_commit": git_commit()}
    if extra: state.update(extra)
    tmp = path.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, path)


def load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def export_weights(ckpt_path, out_path):
    """Weights-only artefact for deployment (Phase 8)."""
    s = load(ckpt_path); torch.save(s["model"], out_path)
    return hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
