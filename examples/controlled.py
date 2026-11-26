"""Fit multiple aligned groups with a different observed input in each group."""
import numpy as np
import torch

from dysco import fit


if __name__ == "__main__":
    torch.manual_seed(11)
    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    dt = 0.05
    time = np.arange(160) * dt
    u = np.stack([np.cos(time), np.sin(time)])[:, :, None]
    state = np.zeros((2, len(time), 1))
    for t in range(1, len(time)):
        state[:, t] = state[:, t - 1] + dt * (-state[:, t - 1] + u[:, t - 1])
    signal = state @ rng.normal(size=(1, 6))
    views = signal[:, None] + 0.03 * rng.normal(size=(2, 3, len(time), 6))
    model = fit(views, controls=u, dt=dt, latent_dim=1, degree=1, steps=50)
    with torch.no_grad():
        z = model.encode(views[0, 0])
        forecast = model.rollout(z[0], 10, controls=u[0, :11])
    print("Controlled forecast:", tuple(forecast.shape))
    print(*model.equations(), sep="\n")
