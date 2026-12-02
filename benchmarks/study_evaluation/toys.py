import hashlib
import time

import torch
from torch.nn import functional as F

from examples.regression_fit.common import (
    EXTRA_TASKS,
    TASKS,
    AttnRegressor,
    Config,
    draw_x,
    fit_stats,
    make_problem,
    target,
)

from .methods import attention, synchronize

TASK_NAMES = {**TASKS, **EXTRA_TASKS}


class FullPrecisionRegressor(AttnRegressor):
    """The existing regressor rounds each projection to BF16; the FP32 control retains it."""

    def qkv(self, x):
        hidden = F.gelu(self.embed(self.features(x)))
        shape = (*x.shape, self.cfg.heads, self.cfg.head_dim)
        return tuple(proj(hidden).reshape(shape) for proj in (self.wq, self.wk, self.wv))


def initial_digest(model):
    # Match identical initial parameter bytes across devices and backend classes.
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit(method, task, density, args, device):
    cfg = Config(batch=1, seq=args.toy_length, heads=args.heads, seed=args.seed, steps=args.steps)
    torch.manual_seed(cfg.seed)
    model_type = FullPrecisionRegressor if method == "fp32" else AttnRegressor
    model = model_type(cfg).to(device)
    if method == "fp32":
        assert all(t.dtype == torch.float32 for t in model.parameters())
    problem = make_problem(cfg, task, device)
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    # Precompute fresh, independent draws outside the timed region so that CPU data
    # generation and PCIe transfer do not distort method timing on different hosts.
    batches = torch.stack([draw_x(cfg, gen) for _ in range(cfg.steps)]).to(device)
    labels = target(batches, task)
    fn = attention(method, density)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    model_hash = initial_digest(model)
    for _ in range(args.warmup):
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(model(batches[0], fn), labels[0]).backward()

    losses = torch.empty(cfg.steps, device=device)
    synchronize(device)
    started = time.perf_counter()
    for index, x in enumerate(batches.unbind()):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x, fn), labels[index])
        loss.backward()
        optimizer.step()
        losses[index] = loss.detach()
    synchronize(device)
    elapsed = time.perf_counter() - started
    assert torch.isfinite(losses).all()
    with torch.no_grad():
        x_eval, y_eval = problem["x_eval"], problem["y_eval"]
        prediction = model(x_eval, fn)
        assert torch.isfinite(prediction).all()
    return {
        "task": task,
        "formula": TASK_NAMES[task],
        "steps": cfg.steps,
        "seed": cfg.seed,
        "warmup_without_updates": args.warmup,
        "initial_parameters_sha256": model_hash,
        "batch": cfg.batch,
        "sequence_length": cfg.seq,
        "heads": cfg.heads,
        "head_dim": cfg.head_dim,
        "optimizer": "Adam",
        "lr": cfg.lr,
        "full_step_ms_mean": elapsed * 1000 / cfg.steps,
        "losses": losses.cpu().tolist(),
        "held_out": fit_stats(prediction, x_eval, y_eval),
        "x_eval": x_eval.flatten().cpu().tolist(),
        "target_eval": y_eval.flatten().cpu().tolist(),
        "pred_eval": prediction.flatten().cpu().tolist(),
    }
