import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import macro_f1_score
from src.training.trainer import Trainer

CLASSES = ["benign", "malignant", "normal"]


def _tiny_loaders():
    images = torch.rand(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 1])
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=2)
    return loader, loader


def _tiny_model():
    return torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, len(CLASSES))
    )


def _checkpoint_metric(y_true, y_pred):
    return sum(1 for t, p in zip(y_true, y_pred) if t == p == "malignant")


def test_fit_runs_real_epochs_and_logs_macro_f1_for_every_epoch(tmp_path):
    model = _tiny_model()
    train_loader, val_loader = _tiny_loaders()
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=torch.nn.CrossEntropyLoss(),
        classes=CLASSES,
        checkpoint_metric_fn=_checkpoint_metric,
        checkpoint_dir=tmp_path,
        seed=42,
    )

    history = trainer.fit(train_loader, val_loader, epochs=2)

    assert len(history) == 2
    assert all(isinstance(record["macro_f1"], float) for record in history)
    assert (tmp_path / "best.pt").exists()


def test_checkpoint_selection_picks_the_epoch_with_the_best_metric(tmp_path):
    model = _tiny_model()
    train_loader, val_loader = _tiny_loaders()
    # Canned per-epoch validation outputs via dependency injection, mirroring
    # src/data/busi_paths.py's downloader-injection pattern: epoch 1's
    # malignant recall is worse than epoch 2's.
    canned_results = iter(
        [
            (["benign", "malignant"], ["benign", "benign"], None),
            (["benign", "malignant"], ["benign", "malignant"], None),
        ]
    )

    def fake_evaluate(model, val_loader, device):
        return next(canned_results)

    trainer = Trainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=torch.nn.CrossEntropyLoss(),
        classes=CLASSES,
        checkpoint_metric_fn=lambda y_true, y_pred: sum(
            1 for t, p in zip(y_true, y_pred) if t == p == "malignant"
        ),
        checkpoint_dir=tmp_path,
        seed=42,
    )

    history = trainer.fit(train_loader, val_loader, epochs=2, evaluate_fn=fake_evaluate)

    assert [record["is_best"] for record in history] == [False, True]
    assert history[0]["checkpoint_metric"] == 0
    assert history[1]["checkpoint_metric"] == 1
    assert history[0]["macro_f1"] == macro_f1_score(
        ["benign", "malignant"], ["benign", "benign"], CLASSES
    )


def test_evaluate_runs_a_real_forward_pass_and_returns_label_strings(tmp_path):
    model = _tiny_model()
    _, val_loader = _tiny_loaders()
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=torch.nn.CrossEntropyLoss(),
        classes=CLASSES,
        checkpoint_metric_fn=_checkpoint_metric,
        checkpoint_dir=tmp_path,
        seed=42,
    )

    y_true, y_pred, y_probs = trainer.evaluate(val_loader)

    assert y_true == ["benign", "malignant", "normal", "malignant"]
    assert all(pred in CLASSES for pred in y_pred)
    assert y_probs.shape == (4, len(CLASSES))
