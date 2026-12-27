import torch

from src.utils.feature_scaling import apply_scaler, fit_scaler, load_scaler, save_scaler


def test_fit_scaler_returns_per_column_mean_and_std():
    X = torch.tensor([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])

    mean, std = fit_scaler(X)

    assert torch.allclose(mean, torch.tensor([2.0, 20.0]))
    assert torch.allclose(std, X.std(dim=0), atol=1e-6)


def test_apply_scaler_standardizes_to_zero_mean_unit_variance():
    X = torch.tensor([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
    mean, std = fit_scaler(X)

    scaled = apply_scaler(X, mean, std)

    assert torch.allclose(scaled.mean(dim=0), torch.zeros(2), atol=1e-6)
    assert torch.allclose(scaled.std(dim=0), torch.ones(2), atol=1e-6)


def test_apply_scaler_does_not_divide_by_zero_for_constant_columns():
    X = torch.tensor([[5.0], [5.0], [5.0]])
    mean, std = fit_scaler(X)

    scaled = apply_scaler(X, mean, std)

    assert torch.isfinite(scaled).all()


def test_save_and_load_scaler_round_trips(tmp_path):
    X = torch.tensor([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
    mean, std = fit_scaler(X)
    scaler_path = tmp_path / "feature_scaler.pt"

    save_scaler(mean, std, scaler_path)
    loaded_mean, loaded_std = load_scaler(scaler_path)

    assert torch.equal(loaded_mean, mean)
    assert torch.equal(loaded_std, std)
