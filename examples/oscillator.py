"""Learn an autonomous oscillator from four independently corrupted views."""
import numpy as np
import torch

from dysco import fit


def observations():
    rng = np.random.default_rng(7)
    time = np.arange(240) * 0.05
    state = np.column_stack([np.cos(time), np.sin(time)])
    sensors = state @ rng.normal(size=(2, 8))
    return sensors + 0.12 * rng.normal(size=(4, *sensors.shape))


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(1)
    views = observations()
    model = fit(views[:3], dt=0.05, latent_dim=2, degree=1, steps=100)
    with torch.no_grad():
        z = model.encode(views[3])
        prediction = model.rollout(z[0], 10)
    print("Held-out embedding:", tuple(z.shape))
    print("Forecast including the initial state:", tuple(prediction.shape))
    print(*model.equations(), sep="\n")
