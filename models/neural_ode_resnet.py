"""Neural-ODE counterpart of PreActResNet.

GroupNorm instead of BatchNorm inside the ODE function: BN's running stats and
batch-stat semantics interact badly with the adjoint method (the function
called during the reverse pass must be stateless w.r.t. the forward batch).
GroupNorm is the standard workaround.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint_adjoint as odeint


def _gn(w):
    return nn.GroupNorm(min(4, w), w)


class ODEFunc(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.gn1 = _gn(w)
        self.conv1 = nn.Conv2d(w, w, 3, padding=1, bias=False)
        self.gn2 = _gn(w)
        self.conv2 = nn.Conv2d(w, w, 3, padding=1, bias=False)

    def forward(self, t, x):
        h = self.conv1(F.relu(self.gn1(x)))
        h = self.conv2(F.relu(self.gn2(h)))
        return h


class ODEBlock(nn.Module):
    def __init__(self, w, t1=1.0, method="rk4", rtol=1e-3, atol=1e-3, step_size=0.5):
        super().__init__()
        self.f = ODEFunc(w)
        self.method = method
        self.rtol = rtol
        self.atol = atol
        self.step_size = step_size
        self.register_buffer("t", torch.tensor([0.0, t1]))

    def forward(self, x):
        kwargs = dict(method=self.method)
        if self.method in ("dopri5", "dopri8", "bosh3", "fehlberg2", "adaptive_heun"):
            kwargs.update(rtol=self.rtol, atol=self.atol)
        else:
            kwargs.update(options={"step_size": self.step_size})
        out = odeint(self.f, x, self.t, **kwargs)
        return out[1]


class NeuralODEResNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=10, n_ode_blocks=1, width=16):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, width, 3, padding=1, bias=False)
        self.blocks = nn.ModuleList([ODEBlock(width) for _ in range(n_ode_blocks)])
        self.gn_out = _gn(width)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        x = F.relu(self.gn_out(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)
