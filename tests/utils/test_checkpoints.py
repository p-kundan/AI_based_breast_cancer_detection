import torch

from src.utils.checkpoints import load_checkpoint_for_eval


def test_loads_weights_and_sets_eval_mode(tmp_path):
    source = torch.nn.Linear(4, 2)
    checkpoint_path = tmp_path / "best.pt"
    torch.save(source.state_dict(), checkpoint_path)

    target = torch.nn.Linear(4, 2)
    loaded = load_checkpoint_for_eval(target, checkpoint_path, device="cpu")

    assert loaded is target
    assert not loaded.training
    for source_param, target_param in zip(source.parameters(), loaded.parameters()):
        assert torch.equal(source_param, target_param)


def test_raises_on_missing_checkpoint(tmp_path):
    model = torch.nn.Linear(4, 2)

    try:
        load_checkpoint_for_eval(model, tmp_path / "missing.pt", device="cpu")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass
