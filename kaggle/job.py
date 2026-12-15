"""Build and push a private Kaggle script kernel that unpacks this repo at an exact commit (embedded as a
base64 `git archive` bundle, so nothing has to be pushed anywhere), runs the given shell commands on
2x T4, and leaves results in /kaggle/working/out.

  python kaggle/job.py --name a-resnet50 --commit <sha> --cmd "python -m training.train_ddp --config configs/resnet50.yaml --data /kaggle/temp/stl10 --out /kaggle/working/out/A"

Requires the Kaggle CLI and a token in ~/.kaggle/access_token. Nothing secret is written to the kernel.
The Kaggle account that owns the kernel must be given with --user <name> or the KAGGLE_USERNAME environment variable.
Fetch results:  kaggle kernels status <user>/<slug>;  kaggle kernels output <user>/<slug> -p <dir>
"""
import argparse, base64, json, os, subprocess, tempfile
from pathlib import Path

REPO = "https://github.com/freeknowledge2/Object-Recognition.git"
TEMPLATE = '''
import os, subprocess, sys, time, json
def sh(c):
    print("+", c, flush=True); t = time.time(); r = subprocess.run(c, shell=True)
    print(f"[exit {{r.returncode}} after {{time.time()-t:.0f}}s]", flush=True)
    if r.returncode: sys.exit(r.returncode)
os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"
sh("nvidia-smi || true")
import base64, io, tarfile
BUNDLE = "{bundle}"
os.makedirs("/kaggle/temp/repo", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall("/kaggle/temp/repo", filter="data")
os.environ["GIT_COMMIT"] = "{commit}"
os.chdir("/kaggle/temp/repo"); os.makedirs("/kaggle/working/out", exist_ok=True)
open("/kaggle/working/out/code_commit.txt", "w").write("{commit}\\n")
sh("pip install -q pyyaml >/dev/null 2>&1 || true")
sh("python -c 'import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.cuda.device_count())' | tee /kaggle/working/out/versions.txt")
sh("pip freeze > /kaggle/working/out/pip_freeze.txt")
{commands}
sh("find /kaggle/working/out -name last.pt -delete; du -sh /kaggle/working/out")
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--commit", required=True)
    ap.add_argument("--cmd", action="append", required=True); ap.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME"),
                                                          help="Kaggle username (default: $KAGGLE_USERNAME)")
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--dataset", action="append", default=[], help="private Kaggle dataset <user>/<slug>, mounted under /kaggle/input")
    a = ap.parse_args()
    if not a.user:
        ap.error("Kaggle username required: pass --user <name> or set KAGGLE_USERNAME")
    slug = f"or-{a.name}"
    d = Path(tempfile.mkdtemp(prefix="kjob_")); cmds = "\n".join(f"sh({c!r})" for c in a.cmd)
    root = Path(__file__).resolve().parents[1]
    tgz = subprocess.check_output(["git", "archive", "--format=tar.gz", a.commit, "--", ".", ":(exclude)*.pt", ":(exclude)*.png", ":(exclude)*.npz", ":(exclude)*.csv.gz"], cwd=root)
    bundle = base64.b64encode(tgz).decode()
    (d / "run.py").write_text(TEMPLATE.format(repo=REPO, commit=a.commit, commands=cmds, bundle=bundle))
    meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": not a.cpu, "enable_internet": True, "dataset_sources": a.dataset, "competition_sources": [],
            "kernel_sources": []}
    if not a.cpu: meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(d, f"bundle {len(tgz)/1024:.0f} KiB")
    if not a.dry:
        args = ["kaggle", "kernels", "push", "-p", str(d)] + ([] if a.cpu else ["--accelerator", "NvidiaTeslaT4"])
        subprocess.check_call(args)


if __name__ == "__main__":
    main()
