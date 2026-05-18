"""Neural-ODE training loop. One ODEBlock takes the place of the residual stack."""
import time
import torch
import torch.nn.functional as F

from train.baseline import _eval


def train_ode(in_ch, width, train_loader, test_loader,
              budget_sec, device, log, eval_every_sec=10.0,
              method="rk4", rtol=1e-3, atol=1e-3, step_size=0.5):
    from models.neural_ode_resnet import NeuralODEResNet  # lazy: needs torchdiffeq
    model = NeuralODEResNet(in_ch=in_ch, n_ode_blocks=1, width=width).to(device)
    # tune integrator
    for b in model.blocks:
        b.method = method
        b.rtol = rtol
        b.atol = atol
        b.step_size = step_size
    log(f"[ode] integrator={method} "
        + (f"rtol={rtol} atol={atol}" if method == "dopri5" else f"step_size={step_size}"))

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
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
                log(f"[ode] t={now:6.1f}s step={step:5d} loss={l:.4f} acc={a:.4f}")
                last_eval = now
    now = time.time() - t0
    l, a = _eval(model, test_loader, device)
    curve.append({"t": now, "loss": l, "acc": a, "step": step})
    log(f"[ode] FINAL t={now:6.1f}s loss={l:.4f} acc={a:.4f}")
    return {"name": "neural_ode", "curve": curve, "final_acc": a, "wall": now}
