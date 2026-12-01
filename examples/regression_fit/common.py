# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Shared pieces of the regression-fit check: the problem, the model, metrics, training.

The problem is deliberately tiny. Each batch row holds ``S`` scalar sample points
``x`` and a target ``y = f(x)``, where ``f`` is a straight line or a sine curve on a
slope (one task per run). The points are redrawn every step, so the model has to learn
the function rather than memorise one point set; the held-out set measures the fit. The
model embeds ``x`` with Fourier features, projects to ``q, k, v`` for ``H`` heads of
``D = 128`` (the head dim every backend supports), runs ONE attention call and reads
``y`` off a linear head. Attention is the only path from ``x`` to ``y``, so
the model can only fit by learning kernel regression over the points: every gradient
that reaches the parameters passes through the backend under test.

Both venvs (the project's and nunchux-omni's, for PiSA) load the same saved problem
and initial parameters from :func:`save_problem` / :func:`load_problem`, so their runs
are comparable step for step.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn

AttnFn = Callable[[Tensor, Tensor, Tensor], Tensor]
"""``(q, k, v) [B, S, H, D] bf16 -> out [B, S, H, D]`` (any float dtype)."""

TASKS: dict[str, str] = {"line": "y = 2x - 1", "curve": "y = sin(3x) + 0.5x"}
"""The two regression targets; a run fits one of them on every batch row."""

EXTRA_TASKS: dict[str, str] = {
    "quadratic": "y = x^2 + x",
    "trig": "y = sin(2x) + cos(3x)",
    "sin": "y = sin(x)",
}
"""Further targets :func:`target` knows (not part of the saved problem file)."""

RANDOM_TASKS: dict[str, str] = {
    "fourier0": "random Fourier series, 5 terms (seed 0)",
    "fourier1": "random Fourier series, 5 terms (seed 1)",
    "fourier2": "random Fourier series, 5 terms (seed 2)",
    "cubic0": "random cubic (seed 0)",
    "tanh0": "random tanh network, 16 units (seed 0)",
    "tanh1": "random tanh network, 16 units (seed 1)",
    "pwl0": "random piecewise-linear, 8 pieces on [-2, 2] (seed 0)",
    "pwl1": "random piecewise-linear, 8 pieces on [-2, 2] (seed 1)",
}
"""Targets whose coefficients come from a seeded generator: family name, then the seed."""


@dataclass(frozen=True)
class Config:
    """Problem and model sizes."""

    batch: int = 2
    seq: int = 1024
    heads: int = 2
    head_dim: int = 128
    n_freq: int = 8
    x_lo: float = -2.0
    x_hi: float = 2.0
    seed: int = 2026
    steps: int = 600
    lr: float = 2e-3


# ------------------------------------------------------------------ problem


def target(x: Tensor, task: str) -> Tensor:
    """``f(x)`` for one of :data:`TASKS`."""
    if task == "line":
        return 2.0 * x - 1.0
    if task == "curve":
        return torch.sin(3.0 * x) + 0.5 * x
    if task == "quadratic":
        return x * x + x
    if task == "trig":
        return torch.sin(2.0 * x) + torch.cos(3.0 * x)
    if task == "sin":
        return torch.sin(x)
    if task in RANDOM_TASKS:
        return _random_target(x, task)
    known = sorted({**TASKS, **EXTRA_TASKS, **RANDOM_TASKS})
    raise ValueError(f"unknown task {task!r}; choose from {known}")


def _random_target(x: Tensor, task: str) -> Tensor:
    """A target of :data:`RANDOM_TASKS`; the coefficients are redrawn from the seed each call."""
    kind = task.rstrip("0123456789")
    g = torch.Generator().manual_seed(int(task[len(kind) :]))
    if kind == "fourier":  # five sinusoids, amplitudes falling as 1 / m, frequencies in [0.5, 4]
        amp = torch.randn(5, generator=g) / torch.arange(1, 6)
        freq = 0.5 + 3.5 * torch.rand(5, generator=g)
        phase = 2.0 * math.pi * torch.rand(5, generator=g)
        amp, freq, phase = (t.to(x.device) for t in (amp, freq, phase))
        return (amp * torch.sin(x.unsqueeze(-1) * freq + phase)).sum(-1)
    if kind == "cubic":
        c = torch.randn(4, generator=g).tolist()
        return c[0] + c[1] * x + 0.5 * c[2] * x * x + 0.2 * c[3] * x**3
    if kind == "tanh":  # one hidden layer of 16 tanh units
        w1 = (2.0 * torch.randn(16, generator=g)).to(x.device)
        b1 = torch.randn(16, generator=g).to(x.device)
        w2 = (torch.randn(16, generator=g) / 4).to(x.device)
        return (torch.tanh(x.unsqueeze(-1) * w1 + b1) * w2).sum(-1)
    if kind == "pwl":  # nine random values at the knots -2, -1.5, .., 2, joined by lines
        vals = torch.randn(9, generator=g).to(x.device)
        cell = torch.clamp(((x + 2.0) / 0.5).floor().long(), 0, 7)
        t = (x + 2.0) / 0.5 - cell
        return vals[cell] * (1.0 - t) + vals[cell + 1] * t
    raise ValueError(f"unknown random task {task!r}")


def draw_x(cfg: Config, g: torch.Generator) -> Tensor:
    """``[B, S]`` sample points, uniform on ``[x_lo, x_hi]`` from the CPU generator ``g``."""
    return cfg.x_lo + (cfg.x_hi - cfg.x_lo) * torch.rand(cfg.batch, cfg.seq, generator=g)


def make_problem(cfg: Config, task: str, device: torch.device | str) -> dict[str, Tensor]:
    """A fixed point set ``x, y`` (for gradient checks) and a held-out ``x_eval, y_eval``."""
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    x, x_eval = draw_x(cfg, g).to(device), draw_x(cfg, g).to(device)
    return {"x": x, "y": target(x, task), "x_eval": x_eval, "y_eval": target(x_eval, task)}


# -------------------------------------------------------------------- model


class AttnRegressor(nn.Module):
    """Fourier features -> embed -> (q, k, v) -> one attention call -> linear head."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        width = cfg.heads * cfg.head_dim
        self.freqs = nn.Parameter(
            torch.arange(1, cfg.n_freq + 1, dtype=torch.float32) * (math.pi / 2), False
        )
        self.embed = nn.Linear(2 * cfg.n_freq + 1, width)
        self.wq = nn.Linear(width, width, bias=False)
        self.wk = nn.Linear(width, width, bias=False)
        self.wv = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 1)

    def features(self, x: Tensor) -> Tensor:
        """``[B, S] -> [B, S, 2 n_freq + 1]``: ``x``, ``sin(w x)``, ``cos(w x)``."""
        ang = x.unsqueeze(-1) * self.freqs
        return torch.cat([x.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)

    def qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The bf16 ``[B, S, H, D]`` operands the backend sees."""
        b, s = x.shape
        e = torch.nn.functional.gelu(self.embed(self.features(x)))
        shape = (b, s, self.cfg.heads, self.cfg.head_dim)
        return tuple(  # type: ignore[return-value]
            proj(e).view(shape).to(torch.bfloat16) for proj in (self.wq, self.wk, self.wv)
        )

    def readout(self, out: Tensor) -> Tensor:
        """``[B, S, H, D] -> [B, S]`` predictions in fp32."""
        b, s = out.shape[:2]
        return self.head(out.float().reshape(b, s, -1)).squeeze(-1)

    def forward(self, x: Tensor, attn: AttnFn) -> Tensor:
        q, k, v = self.qkv(x)
        return self.readout(attn(q, k, v))


def new_model(cfg: Config, device: torch.device | str) -> AttnRegressor:
    """A freshly initialised model with the config's seed."""
    torch.manual_seed(cfg.seed)
    return AttnRegressor(cfg).to(device)


def save_problem(path: str, cfg: Config, device: torch.device | str = "cuda") -> None:
    """Write the config, the initial parameters and both tasks' point sets for another venv."""
    model = new_model(cfg, device)
    blob: dict[str, Any] = {
        "cfg": asdict(cfg),
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    for task in TASKS:
        blob[task] = {k: v.cpu() for k, v in make_problem(cfg, task, device).items()}
    torch.save(blob, path)


def load_problem(
    path: str, task: str, device: torch.device | str = "cuda"
) -> tuple[Config, AttnRegressor, dict[str, Tensor]]:
    """The saved ``(cfg, model at its initial parameters, point sets of task)``."""
    blob = torch.load(path, map_location="cpu")
    cfg = Config(**blob["cfg"])
    model = AttnRegressor(cfg)
    model.load_state_dict(blob["model"])
    return cfg, model.to(device), {k: v.to(device) for k, v in blob[task].items()}


# ------------------------------------------------------------------ metrics


def distance(got: Tensor, ref: Tensor) -> dict[str, float]:
    """cosine, relative L2 (rRMSE) and max-abs of ``got`` against ``ref``."""
    g, r = got.detach().float().flatten(), ref.detach().float().flatten()
    return {
        "cos": float(torch.nn.functional.cosine_similarity(g, r, dim=0)),
        "rrmse": float((g - r).norm() / r.norm().clamp(min=1e-30)),
        "maxabs": float((g - r).abs().max()),
    }


def floor_ratio(kernel: Tensor, truth: Tensor, floor: Tensor) -> float:
    """The FlashAttention noise-floor ratio ``maxabs(kernel - truth) / maxabs(floor - truth)``."""
    ke = float((kernel.float() - truth.float()).abs().max())
    fe = float((floor.float() - truth.float()).abs().max())
    if fe == 0.0:
        return 0.0 if ke == 0.0 else float("inf")
    return ke / fe


def bf16_reference(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """A genuinely bf16 attention (scale on K): the noise-floor implementation."""
    qh, kh, vh = (t.to(torch.bfloat16).transpose(1, 2) for t in (q, k, v))
    s = qh @ (kh * scale).transpose(-1, -2)
    p = torch.softmax(s.float(), dim=-1).to(torch.bfloat16)
    return (p @ vh).transpose(1, 2)


def fp32_reference(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """The fp32 closed form on the bf16 operands (the truth)."""
    from nunchux.attnbwd.backends.reference import reference_forward

    return reference_forward(q.float(), k.float(), v.float(), scale=scale)[0]


def torch_sdpa(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """PyTorch's own attention with autograd, bf16, ``[B, S, H, D]`` layout."""
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    return torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, scale=scale).transpose(
        1, 2
    )


def grads_of(
    fn: AttnFn, q: Tensor, k: Tensor, v: Tensor, dout: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(out, dq, dk, dv)`` in fp32 for ``fn`` with the given upstream gradient."""
    q_, k_, v_ = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out = fn(q_, k_, v_)
    dq, dk, dv = torch.autograd.grad(out, (q_, k_, v_), dout.to(out.dtype))
    return out.detach().float(), dq.float(), dk.float(), dv.float()


# ------------------------------------------------------------------ training


def loss_and_grads(model: AttnRegressor, attn: AttnFn, x: Tensor, y: Tensor) -> dict[str, Any]:
    """One full-batch MSE evaluation with every gradient the report needs.

    Returns the loss, the attention operands and their gradients at the backend
    boundary (``q, k, v, out, dout, dq, dk, dv``) and the parameter gradients.
    """
    model.zero_grad(set_to_none=True)
    q, k, v = model.qkv(x)
    for t in (q, k, v):
        t.retain_grad()
    out = attn(q, k, v)
    out.retain_grad()
    pred = model.readout(out)
    loss = torch.nn.functional.mse_loss(pred, y)
    loss.backward()
    params = {
        n: p.grad.detach().float().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return {
        "loss": float(loss),
        "q": q.detach(),
        "k": k.detach(),
        "v": v.detach(),
        "out": out.detach().float(),
        "dout": out.grad.detach().float(),
        "dq": q.grad.detach().float(),
        "dk": k.grad.detach().float(),
        "dv": v.grad.detach().float(),
        "params": params,
    }


def fit_stats(pred: Tensor, x: Tensor, y: Tensor) -> list[dict[str, float]]:
    """Per batch row: MSE, R^2 and the least-squares line ``pred ~ slope x + intercept``."""
    rows = []
    for b in range(x.shape[0]):
        xb, yb, pb = x[b].double(), y[b].double(), pred[b].double()
        mse = float(((pb - yb) ** 2).mean())
        r2 = 1.0 - float(((pb - yb) ** 2).sum() / ((yb - yb.mean()) ** 2).sum())
        xc = xb - xb.mean()
        slope = float((xc * (pb - pb.mean())).sum() / (xc * xc).sum())
        rows.append(
            {
                "mse": mse,
                "r2": r2,
                "slope": slope,
                "intercept": float(pb.mean() - slope * xb.mean()),
            }
        )
    return rows


def train(
    model: AttnRegressor,
    attn: AttnFn,
    prob: dict[str, Tensor],
    cfg: Config,
    task: str,
    *,
    steps: int | None = None,
) -> dict[str, Any]:
    """Adam on the MSE with a fresh point set every step (seeded, so every backend and
    both venvs see the same points at the same step); returns the loss trajectory and
    the fit on the held-out set."""
    steps = cfg.steps if steps is None else steps
    device = prob["x"].device
    g = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    losses: list[float] = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        x = draw_x(cfg, g).to(device)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x, attn), target(x, task))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        pred_eval = model(prob["x_eval"], attn)
    return {
        "losses": losses,
        "final_loss": losses[-1],
        "ms_per_step": 1e3 * elapsed / steps,
        "eval_fit": fit_stats(pred_eval, prob["x_eval"], prob["y_eval"]),
        "pred_eval": pred_eval.detach().cpu(),
    }


def trajectory_distance(a: list[float], b: list[float]) -> dict[str, float]:
    """How far two loss curves are apart: max and final relative gap."""
    ta, tb = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    rel = (ta - tb).abs() / tb.abs().clamp(min=1e-12)
    return {
        "max_rel": float(rel.max()),
        "final_rel": float(rel[-1]),
        "mean_rel": float(rel.mean()),
    }
