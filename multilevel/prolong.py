"""Coarse correction -> fine prolongation.

Block k of the coarse correction is lifted to fine block 2k. Odd-indexed fine
blocks (2k+1) receive no update. Non-block parameters (stem, bn_out, fc) are
copied 1:1.
"""
import torch


def _coarse_name_to_fine(name_c: str) -> str:
    if name_c.startswith("blocks."):
        parts = name_c.split(".")
        k_c = int(parts[1])
        k_f = 2 * k_c
        return f"blocks.{k_f}." + ".".join(parts[2:])
    return name_c


@torch.no_grad()
def apply_correction(fine, coarse_delta, alpha):
    """In-place fine.params += alpha * P(coarse_delta)."""
    fine_params = dict(fine.named_parameters())
    for n_c, d in coarse_delta.items():
        n_f = _coarse_name_to_fine(n_c)
        p = fine_params.get(n_f)
        if p is None:
            continue
        p.add_(d.to(p.device), alpha=alpha)


@torch.no_grad()
def revert_correction(fine, snap_fine):
    for n, p in fine.named_parameters():
        p.copy_(snap_fine[n])
