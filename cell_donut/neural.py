"""Optional PyTorch refinement with a forward, curve-tangent neural field.

The network learns a positive speed multiplier. Geometry and orientation are
provided by persistent cohomology and the fitted loop, rather than relearned
from noisy expression data. This constraint is an explicit v0.2 method change.
"""

from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from .config import TrainingConfig


def sinkhorn_divergence(x, y, *, reg=0.05, iterations=60, a=None, b=None):
    """Debiased regularized OT with KL entropy and ONE common spatial scale.

    Inputs are already in the pipeline's fixed, RMS-normalized fit space.
    This includes entropy in each regularized OT value, rather than subtracting
    only transport costs under three differently rescaled cost matrices.
    """
    if reg <= 0 or iterations < 1:
        raise ValueError("Require positive reg and iterations.")

    def value(u, v, wu, wv):
        cost = torch.cdist(u, v).square()
        loga = (
            torch.full((len(u),), -np.log(len(u)), device=u.device, dtype=u.dtype)
            if wu is None
            else wu.log()
        )
        logb = (
            torch.full((len(v),), -np.log(len(v)), device=v.device, dtype=v.dtype)
            if wv is None
            else wv.log()
        )
        kernel = -cost / reg
        f, g = torch.zeros_like(loga), torch.zeros_like(logb)
        for _ in range(iterations):
            f = loga - torch.logsumexp(kernel + g[None, :], dim=1)
            g = logb - torch.logsumexp(kernel + f[:, None], dim=0)
        logp = kernel + f[:, None] + g[None, :]
        p = logp.exp()
        # KL(P || a tensor b); missing constant terms cancel for unit mass.
        return (p * (cost + reg * (logp - loga[:, None] - logb[None, :]))).sum()

    return value(x, y, a, b) - 0.5 * value(x, x, a, a) - 0.5 * value(y, y, b, b)


class NeuralField(nn.Module):
    def __init__(self, cycle, hidden=32):
        super().__init__()
        self.register_buffer(
            "curve", torch.as_tensor(cycle.points, dtype=torch.float32)
        )
        self.register_buffer("grid", torch.as_tensor(cycle.grid, dtype=torch.float32))
        self.register_buffer(
            "knots", torch.as_tensor(cycle.spline.x, dtype=torch.float32)
        )
        self.register_buffer(
            "coefficients", torch.as_tensor(cycle.spline.c, dtype=torch.float32)
        )
        self.register_buffer(
            "density", torch.as_tensor(cycle.clock_density, dtype=torch.float32)
        )
        self.period = cycle.config.period
        self.orientation = cycle.config.orientation
        self.attraction = cycle.config.attraction
        self.speed_net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.speed_net[-1].weight)
        nn.init.zeros_(self.speed_net[-1].bias)

    def spline(self, theta, derivative=0):
        angle = torch.remainder(theta - self.knots[0], 2 * np.pi) + self.knots[0]
        index = torch.searchsorted(self.knots, angle.contiguous(), right=True) - 1
        index = index.clamp(0, self.coefficients.shape[1] - 1)
        dx = (angle - self.knots[index])[:, None]
        a, b, c, d = self.coefficients[:, index]
        if derivative == 1:
            return (3 * a * dx + 2 * b) * dx + c
        if derivative == 2:
            return 6 * a * dx + 2 * b
        return ((a * dx + b) * dx + c) * dx + d

    def phase(self, x):
        # Nearest grid cell gives a local branch; Newton updates remain
        # differentiable with respect to x along that branch during ODE training.
        theta = self.grid[torch.cdist(x, self.curve).argmin(dim=1)]
        for _ in range(4):
            delta, tangent = self.spline(theta) - x, self.spline(theta, 1)
            denominator = (
                (tangent.square() + delta * self.spline(theta, 2))
                .sum(1)
                .clamp_min(1e-8)
            )
            step = ((delta * tangent).sum(1) / denominator).clamp(-0.1, 0.1)
            theta = torch.remainder(theta - step, 2 * np.pi)
        return theta

    def multiplier(self, theta):
        features = torch.stack([theta.cos(), theta.sin()], dim=1)
        # Bounded positive multiplier prevents reversal and numerical runaway.
        return torch.exp(2 * torch.tanh(self.speed_net(features).squeeze(1)))

    def angular_speed(self, theta):
        pos = torch.remainder(theta, 2 * np.pi) * len(self.grid) / (2 * np.pi)
        lo = pos.long() % len(self.grid)
        fraction = pos - pos.floor()
        rho = (
            self.density[lo] * (1 - fraction)
            + self.density[(lo + 1) % len(self.grid)] * fraction
        )
        # Normalize every profile to one revolution per configured period.
        # This removes the constant-speed scaling ambiguity exactly on the
        # quadrature grid; finite-step ODE error is evaluated separately.
        normalization = (self.density / self.multiplier(self.grid)).mean() * (2 * np.pi)
        return (
            self.orientation
            * self.multiplier(theta)
            * normalization
            / (self.period * rho)
        )

    def forward(self, x):
        theta = self.phase(x)
        velocity = self.spline(theta, 1) * self.angular_speed(theta)[:, None]
        return velocity - self.attraction / self.period * (x - self.spline(theta))


def rollout(model, x, duration, steps):
    dt = duration / steps
    trajectory = [x]
    for _ in range(steps):
        k1 = model(x)
        k2 = model(x + dt / 2 * k1)
        k3 = model(x + dt / 2 * k2)
        k4 = model(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        trajectory.append(x)
    return torch.stack(trajectory)


def train_field(
    X,
    theta,
    cycle,
    transport,
    landmark_indices,
    config: TrainingConfig,
    seed=0,
    temporal_anchor=None,
):
    """Graph-OT warm start followed by the documented cyclic objective.

    temporal_anchor=(source_fit, target_fit, duration) is distributional and
    optional. Duration is in the same units as CycleConfig.period.
    """
    c = config
    values = asdict(c)
    if (
        c.epochs < 1
        or c.init_epochs < 0
        or c.hidden < 1
        or c.steps < 8
        or c.batch_size < 4
        or c.learning_rate <= 0
        or c.sinkhorn_reg <= 0
        or c.sinkhorn_iterations < 1
        or any(v < 0 for k, v in values.items() if k.endswith("_weight"))
    ):
        raise ValueError(
            "Invalid training configuration; require epochs>=1, steps>=8, batch_size>=4."
        )
    # fork_rng leaves the caller's global random state unchanged.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = NeuralField(cycle, c.hidden).to(c.device)
    generator = torch.Generator(device=c.device).manual_seed(seed)
    device = torch.device(c.device)
    x = torch.as_tensor(X, dtype=torch.float32, device=device)
    angle = torch.as_tensor(theta, dtype=torch.float32, device=device)
    curve = model.curve
    tangent = model.spline(model.grid, 1)
    tangent_unit = tangent / tangent.norm(dim=1, keepdim=True).clamp_min(1e-8)
    baseline = (
        tangent
        * torch.as_tensor(
            cycle.config.orientation / (cycle.config.period * cycle.clock_density),
            dtype=x.dtype,
            device=device,
        )[:, None]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=c.learning_rate)
    ix = torch.as_tensor(landmark_indices, device=device)
    initial_velocity = torch.as_tensor(transport.velocity, dtype=x.dtype, device=device)
    history = {
        k: []
        for k in (
            "initialization",
            "total",
            "kinetic",
            "stationarity",
            "alignment",
            "cycle",
            "flux",
            "anchor",
        )
    }
    # Project chord displacement onto the recovered tangent. Radial chord bias
    # must not become an inward on-cycle velocity in the warm start.
    init_theta = angle[ix]
    init_tangent = model.spline(init_theta, 1)
    init_unit = (
        cycle.config.orientation
        * init_tangent
        / init_tangent.norm(dim=1, keepdim=True).clamp_min(1e-8)
    )
    target_speed = (initial_velocity * init_unit).sum(1).clamp_min(1e-5)
    init_points = model.spline(init_theta).detach()
    scale = baseline.square().sum(1).mean().clamp_min(1e-6)
    for _ in range(c.init_epochs):
        selected = torch.randperm(len(ix), generator=generator, device=device)[
            : c.batch_size
        ]
        predicted = model(init_points[selected])
        loss = (
            predicted - init_unit[selected] * target_speed[selected, None]
        ).square().sum(1).mean() / scale
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history["initialization"].append(float(loss.detach()))
    sk = {"reg": c.sinkhorn_reg, "iterations": c.sinkhorn_iterations}
    anchor = None
    if temporal_anchor is not None:
        source, target, duration = temporal_anchor
        if duration <= 0:
            raise ValueError("Temporal anchor duration must be positive.")
        anchor = (
            torch.as_tensor(source, dtype=x.dtype, device=device),
            torch.as_tensor(target, dtype=x.dtype, device=device),
            duration,
        )
    weights = torch.as_tensor(cycle.sample_weights, dtype=x.dtype, device=device)
    best, best_loss = None, float("inf")
    for _ in range(c.epochs):
        # Seeds form a localized arc, avoiding zero-motion stationarity matches.
        seed_index = int(
            torch.randint(len(curve), (1,), generator=generator, device=device)
        )
        seeds = curve[(seed_index + torch.arange(4, device=device)) % len(curve)]
        trajectory = rollout(model, seeds, cycle.config.period, c.steps)
        pooled = trajectory[:-1].reshape(-1, x.shape[1])
        selected = torch.randperm(len(pooled), generator=generator, device=device)[
            : c.batch_size
        ]
        # Importance-resampling represents sampling-design-corrected density.
        target_idx = torch.multinomial(
            weights, c.batch_size, replacement=True, generator=generator
        )
        pred = model(curve)
        kinetic = (
            0.5
            * model(trajectory.reshape(-1, x.shape[1])).square().sum(1).mean()
            * cycle.config.period
            / scale
        )
        stat = (
            sinkhorn_divergence(pooled[selected], x[target_idx], **sk)
            if c.stationarity_weight
            else x.new_zeros(())
        )
        align = (
            (
                1
                - cycle.config.orientation
                * (pred * tangent_unit).sum(1)
                / pred.norm(dim=1).clamp_min(1e-8)
            )
            .clamp_min(0)
            .mean()
        )
        closure = (trajectory[-1] - seeds).square().sum(1).mean()
        # Penalize changes from the reference clock. This is a density-flux
        # prior in density mode, and a constant-speed prior in geometric mode.
        normalization = (model.density / model.multiplier(model.grid)).mean() * (
            2 * np.pi
        )
        flux = (model.multiplier(model.grid) * normalization - 1).square().mean()
        anchor_loss = x.new_zeros(())
        if anchor is not None:
            src, tgt, duration = anchor
            src = src[
                torch.randperm(len(src), generator=generator, device=device)[
                    : c.batch_size
                ]
            ]
            tgt = tgt[
                torch.randperm(len(tgt), generator=generator, device=device)[
                    : c.batch_size
                ]
            ]
            anchor_loss = sinkhorn_divergence(
                rollout(model, src, duration, c.steps)[-1], tgt, **sk
            )
        total = (
            c.kinetic_weight * kinetic
            + c.stationarity_weight * stat
            + c.alignment_weight * align
            + c.cycle_weight * closure
            + c.flux_weight * flux
            + c.anchor_weight * anchor_loss
        )
        if not torch.isfinite(total):
            raise FloatingPointError(
                "Non-finite training loss; inspect geometry, time steps, and OT regularization."
            )
        # Checkpoint the parameters that actually produced this measured loss.
        if float(total.detach()) < best_loss:
            best_loss = float(total.detach())
            best = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        for key, value in zip(
            (
                "total",
                "kinetic",
                "stationarity",
                "alignment",
                "cycle",
                "flux",
                "anchor",
            ),
            (total, kinetic, stat, align, closure, flux, anchor_loss),
        ):
            history[key].append(float(value.detach()))
    model.load_state_dict(best)
    model.eval()
    return model, history
