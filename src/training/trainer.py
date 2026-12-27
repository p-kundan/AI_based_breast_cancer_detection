"""
[Input: model, train_loader, val_loader, optimizer, criterion, epochs]
        │
        ▼
[per epoch: train one pass over train_loader (forward/backward/step)]
        │
        ▼
[evaluate_fn(model, val_loader, device) ──► y_true, y_pred, y_probs (str labels)]
        │
        ▼
[checkpoint_metric_fn(y_true, y_pred) ──► score; macro_f1_score ──► logged every epoch]
        │
        ▼
[new best score ──► torch.save(model.state_dict(), checkpoint_dir/"best.pt"), mark is_best]
        │
        ▼
[Output: history (list[dict]), one record per epoch: epoch, checkpoint_metric,
         macro_f1, is_best (True for exactly the globally best epoch so far)]
"""

from pathlib import Path

import numpy as np
import torch

from src.evaluation.metrics import macro_f1_score


class Trainer:
    """Generic training loop, reused across every trainable model in this
    project (classifier now; U-Net and the fusion head's MLP head later).
    Model-specific behavior (loss, checkpoint-selection metric, evaluation)
    is injected rather than hardcoded here.

    Attributes:
        model (torch.nn.Module): Model being trained, moved to `device`.
        optimizer (torch.optim.Optimizer): Optimizer for `model`.
        criterion (Callable): Loss function, called as criterion(logits, labels).
        classes (list[str]): Class names fixing label-index order, used to
            turn predicted/true indices back into label strings for the
            metric functions in `src.evaluation.metrics`.
        checkpoint_metric_fn (Callable[[list[str], list[str]], float]):
            Checkpoint-selection score, called as fn(y_true, y_pred);
            higher is better (e.g. `src.evaluation.metrics.malignant_recall`).
        checkpoint_dir (pathlib.Path): Directory `best.pt` is written to.
        device (str): torch device string.
    """

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        classes,
        checkpoint_metric_fn,
        checkpoint_dir,
        device="cpu",
        seed=42,
    ):
        """
        Args:
            model (torch.nn.Module): Model to train.
            optimizer (torch.optim.Optimizer): Optimizer for `model`'s
                parameters.
            criterion (Callable): Loss function, called as
                criterion(logits, labels).
            classes (list[str]): Class names fixing label-index order.
            checkpoint_metric_fn (Callable[[list[str], list[str]], float]):
                Checkpoint-selection score; higher is better.
            checkpoint_dir (str | pathlib.Path): Directory `best.pt` is
                written to; created (with parents) if it does not exist.
            device (str): torch device string to move `model` and batches
                to.
            seed (int): Random seed governing training-time randomness
                (e.g. data shuffling); does not retroactively seed model
                initialization, which must be seeded before the model is
                constructed.
        """
        torch.manual_seed(seed)
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.classes = classes
        self.checkpoint_metric_fn = checkpoint_metric_fn
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

    def _train_one_epoch(self, train_loader):
        """Run one full pass over `train_loader`, updating `self.model`.

        Args:
            train_loader (torch.utils.data.DataLoader): Yields (images, labels).

        Returns:
            None. `self.model`'s parameters are updated in place.
        """
        self.model.train()
        for images, labels in train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

    def _default_evaluate(self, model, val_loader, device):
        """Run a real forward pass over `val_loader` with no gradient tracking.

        Args:
            model (torch.nn.Module): Model to evaluate.
            val_loader (torch.utils.data.DataLoader): Yields (images, labels).
            device (str): torch device string to move batches to.

        Returns:
            tuple[list[str], list[str], np.ndarray]: (y_true, y_pred, y_probs)
            where y_true/y_pred are label strings (via `self.classes`) and
            y_probs has shape (N, len(self.classes)).
        """
        model.eval()
        y_true, y_pred, batched_probs = [], [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                probs = torch.softmax(model(images), dim=1)
                preds = probs.argmax(dim=1)
                y_true.extend(self.classes[label] for label in labels.tolist())
                y_pred.extend(self.classes[pred] for pred in preds.tolist())
                batched_probs.append(probs.cpu().numpy())
        y_probs = (
            np.concatenate(batched_probs, axis=0)
            if batched_probs
            else np.empty((0, len(self.classes)))
        )
        return y_true, y_pred, y_probs

    def evaluate(self, loader):
        """Run `self.model` over `loader` and return its predictions.

        Public entry point for evaluating any split (val or test) outside
        of `fit`, e.g. to build an `src.evaluation.metrics.
        classification_report` on the held-out test split after training.

        Args:
            loader (torch.utils.data.DataLoader): Yields (images, labels).

        Returns:
            tuple[list[str], list[str], np.ndarray]: (y_true, y_pred,
            y_probs), as `_default_evaluate` returns.
        """
        return self._default_evaluate(self.model, loader, self.device)

    def fit(self, train_loader, val_loader, epochs, evaluate_fn=None):
        """Run training, evaluating and checkpoint-selecting every epoch.

        Args:
            train_loader (torch.utils.data.DataLoader): Yields (images, labels).
            val_loader (torch.utils.data.DataLoader): Yields (images, labels).
            epochs (int): Number of epochs to run.
            evaluate_fn (Callable[[torch.nn.Module, DataLoader, str],
                tuple[list[str], list[str], np.ndarray]] | None):
                Injectable validation step, called as
                evaluate_fn(self.model, val_loader, self.device) and
                returning (y_true, y_pred, y_probs) as label strings and
                a probability array; defaults to a real forward pass over
                val_loader. Injecting this lets checkpoint-selection logic
                be tested with canned validation outputs, mirroring the
                downloader-injection pattern in `src.data.busi_paths`.

        Returns:
            list[dict]: One record per epoch: {"epoch": int,
            "checkpoint_metric": float, "macro_f1": float, "is_best": bool}.
            "is_best" is True for exactly the epoch with the
            highest `checkpoint_metric` seen so far as of the end of
            training (the previous best is unmarked when overtaken), so
            at most one record is True overall.
        """
        evaluate_fn = evaluate_fn or self._default_evaluate
        history = []
        best_score = float("-inf")
        best_index = None

        for epoch in range(epochs):
            self._train_one_epoch(train_loader)
            y_true, y_pred, _ = evaluate_fn(self.model, val_loader, self.device)
            score = self.checkpoint_metric_fn(y_true, y_pred)
            macro_f1 = macro_f1_score(y_true, y_pred, self.classes)

            history.append(
                {
                    "epoch": epoch,
                    "checkpoint_metric": score,
                    "macro_f1": macro_f1,
                    "is_best": False,
                }
            )

            if score > best_score:
                if best_index is not None:
                    history[best_index]["is_best"] = False
                best_score = score
                best_index = len(history) - 1
                history[best_index]["is_best"] = True
                torch.save(self.model.state_dict(), self.checkpoint_dir / "best.pt")

        return history
