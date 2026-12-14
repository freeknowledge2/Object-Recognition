"""Phase 4 hardware check before any long run. Run with torchrun on all GPUs:
  python -m torch.distributed.run --standalone --nproc_per_node=2 -m training.hw_benchmark --data /kaggle/temp/stl10
Checks: device count/names/memory, forward+backward on every GPU, DDP gradient sync (params identical
across ranks after steps), peak VRAM, DataLoader throughput, and 1-GPU vs 2-GPU step throughput."""
from __future__ import annotations
import argparse, json, os, time
import torch, torch.distributed as dist
from torch.utils.data import DataLoader
from datasets import stl10
from datasets.loaders import ArrayDataset
from datasets.transforms import train_transform
from models.factory import Classifier, IMAGENET_MEAN, IMAGENET_STD


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="hw_benchmark.json")
    ap.add_argument("--archs", default="resnet50,efficientnet_v2_s,convnext_tiny"); ap.add_argument("--sizes", default="96,160,224")
    a = ap.parse_args()
    ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ddp: dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else: rank, world = 0, 1
    dev = torch.device("cuda", torch.cuda.current_device()); R = {"world_size": world}
    if rank == 0:
        R["device_count"] = torch.cuda.device_count()
        R["devices"] = [{"name": torch.cuda.get_device_name(i), "mem_GB": torch.cuda.get_device_properties(i).total_memory / 2**30} for i in range(torch.cuda.device_count())]
        R["torch"] = torch.__version__; R["cuda"] = torch.version.cuda; R["cudnn"] = torch.backends.cudnn.version()
        stl10.download(a.data)
    if ddp: dist.barrier()
    # gradient sync check
    m = Classifier("resnet50", pretrained=False).to(dev)
    if ddp: m = torch.nn.parallel.DistributedDataParallel(m, device_ids=[dev.index])
    opt = torch.optim.SGD(m.parameters(), lr=0.1); torch.manual_seed(rank)   # different data per rank
    for _ in range(3):
        x = torch.randn(16, 3, 96, 96, device=dev); y = torch.randint(0, 10, (16,), device=dev)
        opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); opt.step()
    flat = torch.cat([p.detach().flatten() for p in m.parameters()])
    if ddp:
        g = [torch.zeros_like(flat) for _ in range(world)]; dist.all_gather(g, flat)
        if rank == 0: R["ddp_param_max_abs_diff_after_3_steps"] = float(max((g[0] - t).abs().max() for t in g[1:]))
    del m, opt; torch.cuda.empty_cache()
    # dataloader throughput (per process)
    X, y = stl10.load_raw(a.data, "train"); R["dataloader"] = {}
    for size in map(int, a.sizes.split(",")):
        dl = DataLoader(ArrayDataset(X, y, train_transform(size, IMAGENET_MEAN, IMAGENET_STD, {"randaugment": {"n": 2, "m": 9}})),
                        64, shuffle=True, num_workers=4 // world or 1, drop_last=True)
        t = time.time(); n = 0
        for i, (xb, _) in enumerate(dl):
            n += len(xb)
            if i == 20: break
        R["dataloader"][size] = n / (time.time() - t)
    # train-step throughput per arch / size (synthetic tensors, AMP fp16)
    R["train_step"] = {}
    for arch in a.archs.split(","):
        for size in map(int, a.sizes.split(",")):
            torch.cuda.reset_peak_memory_stats(dev)
            m = Classifier(arch, pretrained=False).to(dev).to(memory_format=torch.channels_last)
            if ddp: m = torch.nn.parallel.DistributedDataParallel(m, device_ids=[dev.index])
            opt = torch.optim.AdamW(m.parameters(), 1e-4); sc = torch.amp.GradScaler("cuda"); bs = 64
            x = torch.randn(bs, 3, size, size, device=dev).to(memory_format=torch.channels_last); yb = torch.randint(0, 10, (bs,), device=dev)
            def step():
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16): l = torch.nn.functional.cross_entropy(m(x), yb)
                sc.scale(l).backward(); sc.step(opt); sc.update()
            for _ in range(5): step()
            torch.cuda.synchronize(); t = time.time()
            for _ in range(15): step()
            torch.cuda.synchronize(); dt = (time.time() - t) / 15
            if rank == 0:
                R["train_step"][f"{arch}@{size}"] = {"global_img_per_s": bs * world / dt, "step_ms": dt * 1000,
                                                    "peak_mem_GB_rank0": torch.cuda.max_memory_allocated(dev) / 2**30}
                print(arch, size, R["train_step"][f"{arch}@{size}"], flush=True)
            del m, opt; torch.cuda.empty_cache()
    if rank == 0:
        json.dump(R, open(a.out, "w"), indent=1); print(json.dumps(R, indent=1))
    if ddp: dist.destroy_process_group()


if __name__ == "__main__":
    main()
