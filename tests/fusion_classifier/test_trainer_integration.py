import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import malignant_recall
from src.models.fusion_head import build_fusion_head
from src.training.trainer import Trainer

CLASSES = ["benign", "malignant"]
INPUT_DIM = 10


def _tiny_loader(num_samples, seed):
    generator = torch.Generator().manual_seed(seed)
    features = torch.rand(num_samples, INPUT_DIM, generator=generator)
    labels = torch.randint(0, 2, (num_samples,), generator=generator)
    return DataLoader(TensorDataset(features, labels), batch_size=2)


def _fit_fusion_head(tmp_path, seed):
    model = build_fusion_head(input_dim=INPUT_DIM, num_classes=2, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=torch.nn.CrossEntropyLoss(),
        classes=CLASSES,
        checkpoint_metric_fn=malignant_recall,
        checkpoint_dir=tmp_path,
        seed=seed,
    )
    history = trainer.fit(
        _tiny_loader(8, seed=1), _tiny_loader(4, seed=2), epochs=2
    )
    return model, history


def test_generic_trainer_runs_one_fit_on_the_fusion_head(tmp_path):
    model, history = _fit_fusion_head(tmp_path, seed=42)

    assert len(history) == 2
    assert sum(record["is_best"] for record in history) == 1
    assert (tmp_path / "best.pt").exists()


def test_fixed_seed_reproduces_identical_trained_weights(tmp_path):
    model_a, _ = _fit_fusion_head(tmp_path / "a", seed=42)
    model_b, _ = _fit_fusion_head(tmp_path / "b", seed=42)

    for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(param_a, param_b)
