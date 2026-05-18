"""Walltime-budget driver. Runs all three trainers, dumps results/summary.json,
and calls plot.py to render results/curves.png."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# allow running as `python experiments/run_all.py`
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train.baseline import train_baseline
from train.multilevel import train_multilevel


def pick_device(name: str) -> str:
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


def get_loaders(name, batch, root):
    Path(root).mkdir(parents=True, exist_ok=True)
    if name == "mnist":
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        tr = datasets.MNIST(root, train=True, download=True, transform=tfm)
        te = datasets.MNIST(root, train=False, download=True, transform=tfm)
        in_ch = 1
    elif name == "cifar10":
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.49, 0.48, 0.44), (0.25, 0.24, 0.26)),
        ])
        tr = datasets.CIFAR10(root, train=True, download=True, transform=tfm)
        te = datasets.CIFAR10(root, train=False, download=True, transform=tfm)
        in_ch = 3
    else:
        raise ValueError(name)
    return (
        DataLoader(tr, batch_size=batch, shuffle=True, num_workers=0, pin_memory=False),
        DataLoader(te, batch_size=512, shuffle=False, num_workers=0, pin_memory=False),
        in_ch,
    )


def peak_mem_mb(device: str) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def reset_peak(device: str):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def make_logger(path: Path):
    f = open(path, "a", buffering=1)
    def log(msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
    return log, f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--budget-sec", type=float, default=180.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-root", default="data")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--skip-ode", action="store_true")
    p.add_argument("--ode-budget-sec", type=float, default=None,
                   help="separate budget for the ODE trainer; defaults to --budget-sec")
    args = p.parse_args()

    device = pick_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    log, fh = make_logger(results_dir / "run.log")
    log(f"device={device} dataset={args.dataset} depth={args.depth} "
        f"width={args.width} batch={args.batch} budget={args.budget_sec}s")

    torch.manual_seed(0)
    train_loader, test_loader, in_ch = get_loaders(args.dataset, args.batch, args.data_root)

    out = {"config": vars(args), "device": device, "results": []}

    # baseline
    log("=== baseline ===")
    reset_peak(device)
    r = train_baseline(in_ch, args.depth, args.width, train_loader, test_loader,
                       args.budget_sec, device, log)
    r["peak_mem_mb"] = peak_mem_mb(device)
    out["results"].append(r)

    # multilevel
    log("=== multilevel (two-grid MG/Opt-style) ===")
    reset_peak(device)
    r = train_multilevel(in_ch, args.depth, args.width, train_loader, test_loader,
                         args.budget_sec, device, log)
    r["peak_mem_mb"] = peak_mem_mb(device)
    out["results"].append(r)

    # neural ODE
    if not args.skip_ode:
        log("=== neural ODE (dopri5 + adjoint) ===")
        ode_budget = args.ode_budget_sec or args.budget_sec
        try:
            from train.ode_train import train_ode
            reset_peak(device)
            r = train_ode(in_ch, args.width, train_loader, test_loader,
                          ode_budget, device, log)
            r["peak_mem_mb"] = peak_mem_mb(device)
            out["results"].append(r)
        except Exception as e:
            log(f"[ode] SKIPPED: {type(e).__name__}: {e}")

    summary_path = results_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(out, f, indent=2)
    log(f"wrote {summary_path}")
    fh.close()

    # plot
    try:
        from experiments.plot import plot_summary
        plot_summary(summary_path, results_dir / "curves.png",
                     results_dir / "memory_table.md")
        print(f"wrote {results_dir/'curves.png'}")
    except Exception as e:
        print(f"[plot] failed: {e}")


if __name__ == "__main__":
    main()
