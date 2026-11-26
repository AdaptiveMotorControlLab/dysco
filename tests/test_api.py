import numpy as np
import pytest
import torch

from dysco import AlignedDynamics, fit


def test_aligned_fit_and_state_round_trip():
    torch.manual_seed(5)
    x = np.random.default_rng(5).normal(size=(3, 18, 4))
    model = fit(x, dt=0.05, latent_dim=2, steps=2, batch_size=4)
    z = model.encode(x[0])
    pred = model.rollout(z[0], 3)
    assert pred.shape == (4, 2)
    assert torch.isfinite(pred).all()
    assert len(model.equations()) == 2
    copy = AlignedDynamics(4, 2, 0.05)
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(copy.encode(x[0]), z)
    torch.testing.assert_close(copy.rollout(z[0], 3), pred)
    with pytest.raises(ValueError, match="window"):
        fit(x, dt=0.05, latent_dim=2, window=19)


def test_controlled_field_uses_chronological_inputs_in_both_directions():
    model = AlignedDynamics(2, 1, dt=1.0, degree=1, control_dim=1)
    with torch.no_grad():
        for parameter in model.basis.parameters():
            parameter.zero_()
        model.control.weight.fill_(1)
    controls = [[0.], [1.], [2.]]
    expected = torch.tensor([[0.], [0.5], [2.]])
    torch.testing.assert_close(model.rollout([0.], 2, controls), expected)
    torch.testing.assert_close(model.rollout([2.], 2, controls, backward=True), expected.flip(0))
    assert "u_0" in model.equations()[0]
