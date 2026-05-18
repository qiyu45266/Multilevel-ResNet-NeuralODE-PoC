"""One two-grid V-cycle.

(pre-smooth on fine) -> inject -> (smooth on coarse) -> prolong correction with
backtracking line search -> (post-smooth on fine).

Simplification vs textbook MG/Opt: the MG/Opt right-hand-side term
`v_c = R grad f_h - grad f_c` is not applied. We rely on the line search to
reject pushes that would increase loss. This is documented as a PoC limitation
in README.md.
"""
import torch
import torch.nn.functional as F
from .coarsen import inject_fine_to_coarse, snapshot_params, param_delta
from .prolong import apply_correction, revert_correction


def _sgd_step(model, x, y, opt):
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss.item()


def v_cycle(fine, coarse, opt_fine, opt_coarse, x, y,
            nu1=1, nu_c=3, nu3=1, alphas=(1.0, 0.5, 0.25)):
    # pre-smooth
    for _ in range(nu1):
        _sgd_step(fine, x, y, opt_fine)

    # restriction
    inject_fine_to_coarse(fine, coarse)
    snap_c = snapshot_params(coarse)

    # coarse smoothing
    for _ in range(nu_c):
        _sgd_step(coarse, x, y, opt_coarse)
    delta_c = param_delta(coarse, snap_c)

    # backtracking line search for the prolongation step
    snap_f = snapshot_params(fine)
    with torch.no_grad():
        loss_before = F.cross_entropy(fine(x), y).item()
    best_alpha, best_loss = 0.0, loss_before
    for a in alphas:
        revert_correction(fine, snap_f)
        apply_correction(fine, delta_c, a)
        with torch.no_grad():
            l = F.cross_entropy(fine(x), y).item()
        if l < best_loss:
            best_alpha, best_loss = a, l
    revert_correction(fine, snap_f)
    if best_alpha > 0.0:
        apply_correction(fine, delta_c, best_alpha)

    # post-smooth
    for _ in range(nu3):
        _sgd_step(fine, x, y, opt_fine)

    return best_alpha
