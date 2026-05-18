"""Fine -> coarse parameter injection, plus snapshot/diff helpers.

Block-injection restriction: coarse.blocks[k] inherits from fine.blocks[2*k].
Stem / bn_out / fc are copied verbatim across grids.
"""
import torch


@torch.no_grad()
def inject_fine_to_coarse(fine, coarse):
    assert coarse.depth * 2 == fine.depth, (
        f"coarse depth {coarse.depth} must be half of fine depth {fine.depth}"
    )
    coarse.stem.load_state_dict(fine.stem.state_dict())
    coarse.bn_out.load_state_dict(fine.bn_out.state_dict())
    coarse.fc.load_state_dict(fine.fc.state_dict())
    for k in range(coarse.depth):
        coarse.blocks[k].load_state_dict(fine.blocks[2 * k].state_dict())


@torch.no_grad()
def snapshot_params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


@torch.no_grad()
def param_delta(model, snap):
    return {n: (p.detach() - snap[n]) for n, p in model.named_parameters()}
