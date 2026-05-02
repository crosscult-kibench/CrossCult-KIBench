from __future__ import annotations

from typing import Any, Iterable

from tqdm.auto import tqdm

from knowledge_insertion.dataset.records import SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult


class Trainer:
    def __init__(
        self,
        inserter: BaseInserter,
        train_loader: Iterable,
        val_loader: Iterable | None = None,
        max_train_batches: int | None = None,
    ):
        self.inserter = inserter
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_train_batches = max_train_batches

    def _log(self, message: str) -> None:
        print(f"[trainer] {message}", flush=True)

    def _scalarize(self, value: Any) -> float | int | str | bool | None:
        if value is None:
            return None
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "numel") and value.numel() != 1:
            return None
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, (bool, int, float, str)):
            return value
        return str(value)

    def _format_scalar(self, value: float | int | str | bool) -> str:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:.4f}"
        return value

    def _loss_items(self, losses: LossResult) -> list[tuple[str, float | int | str | bool]]:
        items: list[tuple[str, float | int | str | bool]] = []
        for key, value in (
            ("general", losses.general),
            ("locality", losses.locality),
            ("total", losses.total),
        ):
            scalar = self._scalarize(value)
            if scalar is not None:
                items.append((key, scalar))
        for key, value in losses.extras.items():
            scalar = self._scalarize(value)
            if scalar is not None:
                items.append((key, scalar))
        return items

    def _format_loss_summary(self, losses: LossResult) -> str:
        items = self._loss_items(losses)
        if not items:
            return "no scalar losses"
        return ", ".join(f"{key}={self._format_scalar(value)}" for key, value in items)

    def _accumulate_epoch_metrics(
        self,
        metric_sums: dict[str, float],
        metric_counts: dict[str, int],
        losses: LossResult,
    ) -> None:
        for key, value in self._loss_items(losses):
            if isinstance(value, bool | str):
                continue
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
            metric_counts[key] = metric_counts.get(key, 0) + 1

    def _format_epoch_summary(
        self,
        metric_sums: dict[str, float],
        metric_counts: dict[str, int],
    ) -> str:
        items = []
        for key, total in metric_sums.items():
            count = metric_counts.get(key, 0)
            if count <= 0:
                continue
            items.append(f"avg_{key}={total / count:.4f}")
        return ", ".join(items) if items else "no scalar losses"

    def _progress_postfix(self, case: SingleInsertCase, losses: LossResult) -> dict[str, str]:
        postfix = {"case": case.insert_case.case_id}
        key_map = {"general": "g", "locality": "loc", "total": "total"}
        for key, value in self._loss_items(losses):
            label = key_map.get(key)
            if label is None or isinstance(value, bool | str):
                continue
            postfix[label] = self._format_scalar(float(value))
        return postfix

    def _collect_cases(self, loader: Iterable) -> list[SingleInsertCase]:
        cases: list[SingleInsertCase] = []
        for batch_index, batch in enumerate(loader):
            if self.max_train_batches is not None and batch_index >= self.max_train_batches:
                break
            cases.extend(batch.cases)
        return cases

    def run(self) -> None:
        train_cases = self._collect_cases(self.train_loader)
        val_cases = None if self.val_loader is None else self._collect_cases(self.val_loader)
        training_method = self.inserter.is_training_method()
        epochs = max(self.inserter.training_epochs(), 0) if training_method else 0
        total_cases = len(train_cases) * epochs

        self._log(
            f"begin training: train_cases={len(train_cases)}, val_cases={0 if val_cases is None else len(val_cases)}, epochs={epochs}"
        )
        self.inserter.begin_training(train_cases, val_cases)
        progress = None
        global_step = 0
        if total_cases > 0:
            progress = tqdm(total=total_cases, desc="Training cases", dynamic_ncols=True, leave=True)
        try:
            if training_method:
                for epoch_index in range(epochs):
                    self._log(f"epoch {epoch_index + 1}/{epochs}: start")
                    epoch_metric_sums: dict[str, float] = {}
                    epoch_metric_counts: dict[str, int] = {}
                    epoch_case_count = 0
                    for batch_index, batch in enumerate(self.train_loader):
                        if self.max_train_batches is not None and batch_index >= self.max_train_batches:
                            break
                        for case in batch.cases:
                            global_step += 1
                            epoch_case_count += 1
                            case_id = case.insert_case.case_id
                            self._log(
                                "step "
                                f"{global_step}/{total_cases}: "
                                f"case={case_id}, "
                                f"topic={case.insert_case.topic}, "
                                f"language={case.insert_case.language}, "
                                f"general_probes={len(case.general_probes)}, "
                                f"local_probes={len(case.local_probes)}"
                            )
                            losses = self.inserter.train_case(case)
                            self._accumulate_epoch_metrics(epoch_metric_sums, epoch_metric_counts, losses)
                            self._log(
                                f"step {global_step}/{total_cases}: case={case_id} done, "
                                f"{self._format_loss_summary(losses)}"
                            )
                            if progress is not None:
                                progress.set_postfix(self._progress_postfix(case, losses))
                                progress.update(1)
                    self._log(
                        f"epoch {epoch_index + 1}/{epochs}: end, cases={epoch_case_count}, "
                        f"{self._format_epoch_summary(epoch_metric_sums, epoch_metric_counts)}"
                    )
        finally:
            if progress is not None:
                progress.close()
            self.inserter.clear_insertions()
            self.inserter.end_training()
            self._log("training finished")
