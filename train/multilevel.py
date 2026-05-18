"""Two-grid trainer. Fine = depth N, coarse = depth N/2."""
import time
import torch
import torch.nn.functional as F

from models.preact_resnet import PreActResNet
from multilevel.vcycle import v_cycle
from train.baseline import _eval


def train_multilevel(in_ch, depth, width, train_loader, test_loader,
                     budget_sec, device, log,
                     eval_every_sec=10.0, nu1=1, nu_c=3, nu3=1):
    assert depth % 2 == 0, "fine depth must be even for two-grid"
    fine = PreActResNet(in_ch=in_ch, depth=depth, width=width).to(device)
    coarse = PreActResNet(in_ch=in_ch, depth=depth // 2, width=width).to(device)

    opt_fine = torch.optim.SGD(fine.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    opt_coarse = torch.optim.SGD(coarse.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

    fine.train()
    coarse.train()

    curve = []
    alpha_log = []
    t0 = time.time()
    last_eval = -1e9
    step = 0
    while time.time() - t0 < budget_sec:
        for x, y in train_loader:
            now = time.time() - t0
            if now >= budget_sec:
                break
            x, y = x.to(device), y.to(device)
            alpha = v_cycle(
                fine, coarse, opt_fine, opt_coarse, x, y,
                nu1=nu1, nu_c=nu_c, nu3=nu3,
            )
            alpha_log.append(alpha)
            step += 1
            if now - last_eval >= eval_every_sec:
                l, a = _eval(fine, test_loader, device)
                recent_alpha = sum(alpha_log[-32:]) / max(len(alpha_log[-32:]), 1)
                curve.append({"t": now, "loss": l, "acc": a, "step": step,
                              "mean_alpha": recent_alpha})
                log(f"[multilevel] t={now:6.1f}s vcycle={step:5d} "
                    f"loss={l:.4f} acc={a:.4f} alpha_avg={recent_alpha:.3f}")
                last_eval = now
    now = time.time() - t0
    l, a = _eval(fine, test_loader, device)
    curve.append({"t": now, "loss": l, "acc": a, "step": step})
    log(f"[multilevel] FINAL t={now:6.1f}s loss={l:.4f} acc={a:.4f}")
    nz = sum(1 for x in alpha_log if x > 0)
    log(f"[multilevel] prolongation accepted in {nz}/{len(alpha_log)} cycles")
    return {
        "name": "multilevel",
        "curve": curve,
        "final_acc": a,
        "wall": now,
        "alpha_accept_rate": nz / max(len(alpha_log), 1),
    }
