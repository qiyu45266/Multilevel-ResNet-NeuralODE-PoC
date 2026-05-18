"""SGD-momentum baseline on the discrete PreActResNet."""
import time
import torch
import torch.nn.functional as F

from models.preact_resnet import PreActResNet


def _eval(model, loader, device):
    model.eval()
    tot, correct, lsum = 0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            lsum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            tot += y.numel()
    model.train()
    return lsum / tot, correct / tot


def train_baseline(in_ch, depth, width, train_loader, test_loader,
                   budget_sec, device, log, eval_every_sec=10.0):
    model = PreActResNet(in_ch=in_ch, depth=depth, width=width).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    model.train()

    curve = []
    t0 = time.time()
    last_eval = -1e9
    step = 0
    while time.time() - t0 < budget_sec:
        for x, y in train_loader:
            now = time.time() - t0
            if now >= budget_sec:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            step += 1
            if now - last_eval >= eval_every_sec:
                l, a = _eval(model, test_loader, device)
                curve.append({"t": now, "loss": l, "acc": a, "step": step})
                log(f"[baseline] t={now:6.1f}s step={step:5d} loss={l:.4f} acc={a:.4f}")
                last_eval = now
    # final eval
    now = time.time() - t0
    l, a = _eval(model, test_loader, device)
    curve.append({"t": now, "loss": l, "acc": a, "step": step})
    log(f"[baseline] FINAL t={now:6.1f}s loss={l:.4f} acc={a:.4f}")
    return {"name": "baseline", "curve": curve, "final_acc": a, "wall": now}
