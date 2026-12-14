"""Launcher: runs training/train.py on all visible GPUs with torchrun (one process per GPU).
  python -m training.train_ddp --config configs/resnet50.yaml --data /kaggle/temp/stl10 --out /kaggle/working/exp
"""
import subprocess, sys, torch

if __name__ == "__main__":
    n = max(1, torch.cuda.device_count())
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", "-m", "training.train"] + sys.argv[1:]
    print("launching:", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))
