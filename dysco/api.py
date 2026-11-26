"""Fit the submitted DYSCO objective to observations supplied by the caller."""
import math

import torch
from sympy import Symbol
from torch import nn
from torchdiffeq import odeint

from dysco.data.control import ControlSignal
from dysco.model.basis import PolynomialBasis
from dysco.model.encode import MlpEncoder
from dysco.model.losses import contrastive_loss
from dysco.model.potential import KdePotential


class AlignedDynamics(nn.Module):
    """Shared encoder and polynomial field for regularly sampled, aligned views."""

    def __init__(self, observed_dim, latent_dim, dt, degree=2, control_dim=0):
        super().__init__()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        for value in (observed_dim, latent_dim, degree):
            if type(value) is not int or value < 1:
                raise ValueError("observed_dim, latent_dim and degree must be positive integers")
        if type(control_dim) is not int or control_dim < 0:
            raise ValueError("control_dim must be a nonnegative integer")
        self.dt = float(dt)
        self.register_buffer("center", torch.zeros(observed_dim))
        self.register_buffer("scale", torch.ones(observed_dim))
        self.encoder = MlpEncoder(observed_dim, latent_dim, hid_dim=(64, 64), activation="GELU")
        self.basis = PolynomialBasis(n_dim=latent_dim, order=degree, lat_dim=32, hid_dim=[64])
        self.control = nn.Linear(control_dim, latent_dim, bias=False) if control_dim else None

    def _tensor(self, value):
        return torch.as_tensor(value, device=self.center.device, dtype=self.center.dtype)

    def encode(self, observations):
        """Encode a recording (..., time, feature) in the learned coordinates."""
        x = self._tensor(observations)
        if x.ndim < 2 or x.shape[-1] != len(self.center):
            raise ValueError("observations must have shape (..., time, observed_dim)")
        return self.encoder((x - self.center) / self.scale)

    def vector_field(self, states, controls=None):
        """Evaluate dz/dt at states (..., latent_dim) and optional observed inputs."""
        z = self._tensor(states)
        if z.ndim < 1 or z.shape[-1] != self.basis.n_dim:
            raise ValueError("states must have final dimension latent_dim")
        if (controls is None) != (self.control is None):
            raise ValueError("Supply controls exactly when the model was fitted with controls")
        value = self.basis(0, z)
        if controls is not None:
            u = self._tensor(controls)
            if u.shape != (*z.shape[:-1], self.control.in_features):
                raise ValueError("controls must have one control vector per state")
            value = value + self.control(u)
        return value

    def rollout(self, initial, steps, controls=None, *, backward=False):
        """Integrate from one endpoint. Controls always run from earliest to latest."""
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        z = self._tensor(initial)
        times = torch.arange(steps + 1, device=z.device, dtype=z.dtype) * self.dt
        signal = None
        if controls is not None:
            signal = ControlSignal(times, self._tensor(controls))

        def field(t, state):
            return self.vector_field(state, signal(t) if signal is not None else None)

        result = odeint(field, z, times.flip(0) if backward else times, method="rk4")
        return result.movedim(0, -2)

    def equations(self, threshold=0.0):
        """Display the field in learned coordinates, with additive observed input terms."""
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        coeff = self.basis.coeff.detach().cpu()
        rhs = []
        for i, row in enumerate(coeff.T):
            expression = sum(float(c) * term for c, term in zip(row, self.basis.items)
                             if abs(c) > threshold)
            if self.control is not None:
                for j, c in enumerate(self.control.weight[i].detach().cpu()):
                    if abs(c) > threshold:
                        expression += float(c) * Symbol(f"u_{j}")
            rhs.append(f"dx_{i}/dt = {expression.evalf(5) if hasattr(expression, 'evalf') else expression}")
        return rhs


def fit(views, *, dt, latent_dim, controls=None, degree=2, steps=200, window=5,
        batch_size=32, num_views=2, temperature=0.2, learning_rate=0.001, device="cpu"):
    """Fit aligned (view, time, feature) or (group, view, time, feature) arrays.

    All views in a group measure the same trajectory on the same time grid.
    Optional controls have shape (time, control) or (group, time, control).
    The two directions share the encoder, polynomial field and observed controls.
    """
    x = torch.as_tensor(views, device=device, dtype=torch.float32).detach()
    single_group = x.ndim == 3
    if single_group:
        x = x.unsqueeze(0)
    if x.ndim != 4 or min(x.shape) < 1 or not x.isfinite().all():
        raise ValueError("views must be finite, nonempty (group, view, time, feature) data")
    groups, repetitions, length, features = x.shape
    for name, value, minimum in (("steps", steps, 1), ("window", window, 2),
                                 ("batch_size", batch_size, 2), ("num_views", num_views, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if window > length or num_views > repetitions:
        raise ValueError("window and num_views must fit the supplied data")
    if not all(math.isfinite(v) and v > 0 for v in (temperature, learning_rate)):
        raise ValueError("temperature and learning_rate must be finite and positive")

    u = None
    if controls is not None:
        u = torch.as_tensor(controls, device=device, dtype=x.dtype).detach()
        if single_group:
            u = u.unsqueeze(0)
        if u.ndim != 3 or u.shape[:2] != (groups, length) or u.shape[-1] < 1 or not u.isfinite().all():
            raise ValueError("controls must provide one finite input vector per group and time")
    model = AlignedDynamics(features, latent_dim, dt, degree, 0 if u is None else u.shape[-1]).to(device)
    model.center.copy_(x.mean((0, 1, 2)))
    model.scale.copy_(x.std((0, 1, 2), unbiased=False).clamp_min(1e-6))
    potential = KdePotential(latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    nodes = torch.arange(window, device=device)
    for _ in range(steps):
        group = torch.randint(groups, (batch_size,), device=device)
        start = torch.randint(length - window + 1, (batch_size,), device=device)
        times = start[:, None] + nodes
        selected = torch.rand(batch_size, repetitions, device=device).argsort()[:, :num_views]
        z = model.encode(x[group[:, None, None], selected[:, :, None], times[:, None, :]])
        inputs = None
        if u is not None:
            inputs = u[group[:, None], times][:, None].expand(-1, num_views, -1, -1)
        forward = model.rollout(z[..., 0, :], window - 1, inputs)
        backward = model.rollout(z[..., -1, :], window - 1, inputs, backward=True).flip(-2)
        loss = contrastive_loss(forward, backward, z, dt, temperature=temperature, potential=potential)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss. Check input scaling, dt and learning rate.")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()
