# Multilevel + Neural-ODE ResNet Trainer — PoC

Small proof-of-concept for the USI MAI proposal
**"Training of Residual Neural Networks using Multilevel Methods and
Ordinary Differential Equations"** (Krause group; advised by Dr. Hardik
Kothari and Dr. Giacomo Rosilho de Souza).

The point is not to beat any literature baseline. The point is to land
on the thesis already speaking the right vocabulary
(MG/Opt, V-cycle, restriction / prolongation, neural-ODE adjoint),
having actually run them, and not pretend the numerical analysis
machinery is folklore.

## Scope

1. **Baseline.** PreActResNet-N on MNIST trained with SGD-momentum.
   Reference curve for everything else.
2. **Two-grid trainer (MG/Opt-style).** Coarse network = same
   architecture with `N/2` residual blocks. One V-cycle =
   (pre-smooth on fine, restrict to coarse, smooth on coarse,
   prolong correction back, post-smooth on fine). Compare against
   the baseline on equal **wall-clock budget**, not equal epochs —
   the whole pitch of multilevel methods is faster convergence per
   second, not per iteration.
3. **Neural-ODE variant.** Replace each residual stack with
   `torchdiffeq.odeint_adjoint`. Measure peak GPU memory vs the
   discrete ResNet. Plot the same training curve.

The two-grid trainer is the load-bearing part of the demo —
neural-ODE is mostly to show I have actually used the adjoint
method and understand the memory/accuracy trade.

## What this is **not**

- Not a real multilevel optimizer. A faithful implementation
  (Gaedke-Merzhäuser et al., 2021) needs proper recursive V-cycles,
  block-Jacobi-on-residual coarse solver, line search on the coarse
  correction, etc. The PoC stops at two grids and a fixed-step
  coarse smoother. The thesis is the place to do it properly.
- Not a benchmark. MNIST and a tiny ResNet are chosen so the loop
  fits on one consumer GPU and finishes in minutes.

## Layout

```
op4/
├── Makefile
├── requirements.txt
├── README.md
├── data/                       # torchvision auto-download
├── models/
│   ├── preact_resnet.py        # configurable depth N, width W
│   └── neural_ode_resnet.py    # odeint_adjoint variant
├── train/
│   ├── baseline.py             # SGD-momentum, the reference
│   ├── multilevel.py           # two-grid MG/Opt-style trainer
│   └── ode_train.py            # neural-ODE training loop
├── multilevel/
│   ├── coarsen.py              # fine → coarse param injection
│   ├── prolong.py              # coarse correction → fine
│   └── vcycle.py               # one V-cycle = the inner loop
├── experiments/
│   ├── run_all.py              # walltime-budget driver
│   └── plot.py                 # one figure: 3 curves + memory table
└── results/                    # curves.png, summary.json
```

## One-click run

```bash
cd op4
make demo                       # ~12 min on a single 8GB GPU, ~25 min CPU
```

Outputs:

- `results/curves.png` — test-loss vs wall-clock for the three trainers
- `results/summary.json` — final test accuracy, peak memory, wall-clock
- `results/memory_table.md` — discrete-ResNet vs neural-ODE peak alloc

`make demo` runs MNIST only. `make cifar10` is provided but not part
of the email screenshot — kept around so the same harness can be
re-pointed at CIFAR-10 on the cluster later without rewiring.

## Key design choices (the parts a reviewer would actually ask about)

### Coarse model construction (`multilevel/coarsen.py`)

The fine model has `N` residual blocks; the coarse model has `N//2`.
Block `k` of the coarse model is initialised from block `2k` of the
fine model (parameter injection, not averaging — averaging two
adjacent residual blocks is a separate experiment and a known
sharp edge). Non-residual layers (stem, head, BN buffers) are
shared by reference, not copied, so the coarse-grid update writes
through to the fine model automatically for those.

### V-cycle (`multilevel/vcycle.py`)

```
v_cycle(fine, coarse, batch):
    pre_smooth(fine, batch, n=ν1)               # SGD-momentum, ν1 = 1
    inject(fine → coarse)                       # parameter restriction
    g_c = grad(loss_c, coarse) - g_h_to_c       # MG/Opt right-hand side
    smooth(coarse, g_c, n=ν2)                   # ν2 = 3
    δ = coarse.params - coarse.params_pre       # correction
    prolong(δ → fine, alpha = line_search)      # coarse correction up
    post_smooth(fine, batch, n=ν3)              # ν3 = 1
```

The line search `alpha = line_search(fine, δ, batch)` is the
cheapest part to get wrong — without it the coarse correction can
push the fine model uphill. I use Armijo backtracking with a fixed
c1 = 1e-4 and start `alpha = 1.0`. This is enough for MNIST. The
thesis would want something stronger.

### Neural-ODE adjoint (`models/neural_ode_resnet.py`)

```python
from torchdiffeq import odeint_adjoint as odeint

class ODEBlock(nn.Module):
    def __init__(self, f, t1=1.0, method="dopri5", rtol=1e-3, atol=1e-3):
        super().__init__()
        self.f, self.t = f, torch.tensor([0.0, t1])
        self.method, self.rtol, self.atol = method, rtol, atol

    def forward(self, x):
        return odeint(self.f, x, self.t,
                      method=self.method, rtol=self.rtol, atol=self.atol)[1]
```

The headline number to report: peak GPU memory of the ODE variant
vs the discrete ResNet at matched accuracy. With `dopri5` and
adjoint backprop the ODE block should sit at roughly `O(1)` in
depth (per `torchdiffeq`'s own docs), against `O(depth)` for the
discrete one.

## What I would do next (thesis-scope, not PoC-scope)

- Real recursive V-cycle, with the depth of the hierarchy chosen
  from the network depth (e.g. `log2(N)` levels for `N` blocks).
- Galerkin coarsening instead of block injection.
- Move to CIFAR-100 with N=32 on a single A100, then to the cluster.
- For the neural-ODE side: study `rtol/atol` schedules during
  training, and compare adjoint vs `naive` backprop on a depth
  sweep — there is a regime where naive wins and it is worth being
  explicit about it.
