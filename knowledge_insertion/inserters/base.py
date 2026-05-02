import json
import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Sequence

import torch
from torch.nn import functional as F

from knowledge_insertion.dataset.records import BenchmarkProbe, InsertCase, SingleInsertCase
from knowledge_insertion.model_loader.hf_model import InsertedModel


@dataclass
class RunResult:
    text: str = ""
    logits: torch.Tensor | None = None
    log_probs: torch.Tensor | None = None
    labels: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    record_id: str | None = None
    role: str | None = None
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LossResult:
    general: torch.Tensor | None = None
    locality: torch.Tensor | None = None
    total: torch.Tensor | None = None
    extras: Dict[str, torch.Tensor | float | int | str] = field(default_factory=dict)


class BaseInserter(ABC):
    method_name = "base"

    def __init__(self, inserted_model: InsertedModel, config: Dict[str, Any] | None = None):
        self.inserted_model = inserted_model
        self.config = dict(config or {})

    def training_epochs(self) -> int:
        return 1

    def requires_grad_during_training_runs(self) -> bool:
        return False

    def is_training_method(self) -> bool:
        return False

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del train_cases, val_cases
        return None

    def end_training(self) -> None:
        return None

    def train_case(self, case: SingleInsertCase) -> LossResult:
        del case
        raise NotImplementedError(f"{self.__class__.__name__} does not implement train_case().")

    @abstractmethod
    def insert(self, case: InsertCase) -> None:
        raise NotImplementedError

    def _runtime_parameter_deltas(self) -> Dict[str, torch.Tensor] | None:
        return None

    @contextmanager
    def _temporary_max_tokens(self, max_new_tokens: int | None):
        if max_new_tokens is None:
            yield
            return

        original_max_tokens = self.inserted_model.max_tokens
        self.inserted_model.max_tokens = max_new_tokens
        try:
            yield
        finally:
            self.inserted_model.max_tokens = original_max_tokens

    def _zero(self) -> torch.Tensor:
        model = getattr(self.inserted_model, "model", None)
        device = getattr(model, "device", None)
        if device is None:
            return torch.tensor(0.0)
        return torch.tensor(0.0, device=device)

    def _gradient_context(self, grad_enabled: bool):
        return torch.enable_grad() if grad_enabled else torch.no_grad()

    def _record_id(self, record: InsertCase | BenchmarkProbe | Dict[str, Any]) -> str | None:
        if isinstance(record, dict):
            return record.get("case_id") or record.get("probe_id") or record.get("id")
        return getattr(record, "case_id", getattr(record, "probe_id", None))

    def _record_role(self, record: InsertCase | BenchmarkProbe | Dict[str, Any]) -> str | None:
        if isinstance(record, dict):
            return record.get("role")
        return getattr(record, "role", None)

    def _generate_text(
        self,
        record: InsertCase | BenchmarkProbe | Dict[str, Any],
        *,
        max_new_tokens: int | None,
        include_text: bool,
    ) -> str:
        if not include_text:
            return ""

        request = self.prepare_prompt(record)
        with self._temporary_max_tokens(max_new_tokens):
            return self.generate(
                prompt=request["prompt"],
                system_prompt=request["system_prompt"],
                image=request["image"],
            )

    def _finalize_run_result(
        self,
        record: InsertCase | BenchmarkProbe | Dict[str, Any],
        *,
        logits: torch.Tensor,
        labels: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        text: str,
        materialize_log_probs: bool,
        data: Dict[str, Any] | None = None,
    ) -> RunResult:
        log_probs = None
        if materialize_log_probs:
            log_probs = F.log_softmax(logits.to(torch.float32), dim=-1)
        return RunResult(
            text=text,
            logits=logits,
            log_probs=log_probs,
            labels=labels,
            attention_mask=attention_mask,
            record_id=self._record_id(record),
            role=self._record_role(record),
            data=dict(data or {}),
        )

    def run(
        self,
        record: InsertCase | BenchmarkProbe | Dict[str, Any],
        *,
        target_key: str | None = None,
        max_new_tokens: int | None = None,
        include_text: bool = True,
        grad_enabled: bool = False,
        materialize_log_probs: bool = False,
    ) -> RunResult:
        parameter_deltas = self._runtime_parameter_deltas()
        with self._gradient_context(grad_enabled):
            if target_key is None:
                inputs = self.inserted_model.build_prompt_batch([record])
                outputs = self.inserted_model._forward_with_deltas(
                    inputs,
                    labels=None,
                    parameter_deltas=parameter_deltas,
                )
                labels = None
                attention_mask = inputs["attention_mask"].to(device=outputs.logits.device, dtype=torch.float32)
            else:
                inputs, labels = self.inserted_model.build_supervised_batch([record], target_key=target_key)
                outputs = self.inserted_model._forward_with_deltas(
                    inputs,
                    labels=None,
                    parameter_deltas=parameter_deltas,
                )
                attention_mask = inputs["attention_mask"].to(device=outputs.logits.device, dtype=torch.float32)

        text = self._generate_text(
            record,
            max_new_tokens=max_new_tokens,
            include_text=include_text,
        )
        return self._finalize_run_result(
            record,
            logits=outputs.logits.to(torch.float32),
            labels=labels,
            attention_mask=attention_mask,
            text=text,
            materialize_log_probs=materialize_log_probs,
        )

    def _supervised_nll(self, runs: Sequence[RunResult]) -> torch.Tensor:
        total_loss = self._zero()
        total_tokens = self._zero()
        for run in runs:
            if run.labels is None:
                continue
            log_probs = run.log_probs
            if log_probs is None and run.logits is not None:
                log_probs = F.log_softmax(run.logits.to(torch.float32), dim=-1)
            if log_probs is None:
                continue
            shift_log_probs = log_probs[:, :-1, :]
            shift_labels = run.labels[:, 1:]
            token_mask = shift_labels != -100
            if not token_mask.any():
                continue
            total_loss = total_loss + F.nll_loss(
                shift_log_probs[token_mask],
                shift_labels[token_mask],
                reduction="sum",
            )
            total_tokens = total_tokens + token_mask.sum().to(dtype=torch.float32, device=total_loss.device)
        if total_tokens.item() == 0:
            return self._zero()
        return total_loss / total_tokens

    def _locality_kl(self, local_runs: Sequence[RunResult], local_baselines: Sequence[RunResult]) -> torch.Tensor:
        total_kl = self._zero()
        total_weight = self._zero()
        for edited_run, baseline_run in zip(local_runs, local_baselines):
            edited_log_probs = edited_run.log_probs
            if edited_log_probs is None and edited_run.logits is not None:
                edited_log_probs = F.log_softmax(edited_run.logits.to(torch.float32), dim=-1)
            baseline_log_probs = baseline_run.log_probs
            if baseline_log_probs is None and baseline_run.logits is not None:
                baseline_log_probs = F.log_softmax(baseline_run.logits.to(torch.float32), dim=-1)
            if edited_log_probs is None or baseline_log_probs is None:
                continue
            baseline_log_probs = baseline_log_probs.to(device=edited_log_probs.device, dtype=torch.float32)

            labels = edited_run.labels
            if labels is None:
                labels = baseline_run.labels
            if labels is not None:
                labels = labels.to(device=edited_log_probs.device)
                token_mask = labels[:, 1:] != -100
                if not token_mask.any():
                    continue
                edited_answer_log_probs = edited_log_probs[:, :-1, :][token_mask]
                baseline_answer_log_probs = baseline_log_probs[:, :-1, :][token_mask]
                kl = (
                    baseline_answer_log_probs.exp()
                    * (baseline_answer_log_probs - edited_answer_log_probs)
                ).sum(dim=-1)
                total_kl = total_kl + kl.sum()
                total_weight = total_weight + token_mask.sum().to(dtype=torch.float32, device=total_kl.device)
                continue

            mask = edited_run.attention_mask
            if mask is None:
                mask = baseline_run.attention_mask
            if mask is None:
                continue
            mask = mask.to(device=edited_log_probs.device, dtype=torch.float32)
            kl = (baseline_log_probs.exp() * (baseline_log_probs - edited_log_probs)).sum(dim=-1)
            total_kl = total_kl + (kl * mask).sum()
            total_weight = total_weight + mask.sum()
        if total_weight.item() == 0:
            return self._zero()
        return total_kl / total_weight

    def loss(
        self,
        *,
        general_runs: Sequence[RunResult],
        local_runs: Sequence[RunResult],
        local_baselines: Sequence[RunResult],
    ) -> LossResult:
        general_loss = self._supervised_nll(general_runs)
        locality_loss = self._locality_kl(local_runs, local_baselines)
        return LossResult(
            general=general_loss,
            locality=locality_loss,
            total=general_loss + locality_loss,
        )

    def backward(self, losses: LossResult) -> None:
        del losses
        return None

    def build_request(
        self,
        record: InsertCase | BenchmarkProbe | Dict[str, Any],
        target_key: str = "target_answer",
    ) -> Dict[str, Any]:
        return self.inserted_model.record_to_request(record, target_key=target_key)

    def build_messages(
        self,
        record: InsertCase | BenchmarkProbe | Dict[str, Any],
        target_key: str = "target_answer",
        include_target: bool = False,
    ):
        request = self.build_request(record, target_key=target_key)
        assistant_text = request.get("target_text") if include_target else None
        return self.inserted_model.build_messages(
            prompt=request["prompt"],
            system_prompt=request.get("system_prompt"),
            image=request.get("image"),
            assistant_text=assistant_text,
        )

    def build_text_view(
        self,
        record: InsertCase | BenchmarkProbe | Dict[str, Any],
        target_key: str = "target_answer",
        include_target: bool = False,
        add_generation_prompt: bool | None = None,
    ) -> str:
        return self.inserted_model.request_to_text_view(
            record,
            target_key=target_key,
            include_target=include_target,
            add_generation_prompt=add_generation_prompt,
        )

    def prepare_prompt(self, record: InsertCase | BenchmarkProbe | Dict[str, Any]) -> Dict[str, Any]:
        request = self.build_request(record, target_key="target_answer")
        return {
            "prompt": request["prompt"],
            "system_prompt": request.get("system_prompt"),
            "image": request.get("image"),
        }

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        return self.inserted_model.generate(prompt=prompt, system_prompt=system_prompt, image=image)

    def clear_insertions(self) -> None:
        return None

    def save(self, output_dir: str | Path) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        config_path = output_path / "inserter_config.json"
        payload = {
            "method_name": self.method_name,
            "config": self.config,
            "model_path": self.inserted_model.model_path_or_name,
            "max_tokens": self.inserted_model.max_tokens,
            "inserter_state_file": "inserter_state.pt",
        }
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")

        state_path = output_path / "inserter_state.pt"
        torch.save(self.export_state(), state_path)

    def export_state(self) -> Dict[str, Any]:
        return {}

    def load_state(self, state: Dict[str, Any]) -> None:
        del state
        return None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | None,
        inserter_dir: str | Path,
        device: str = "auto",
    ) -> "BaseInserter":
        inserter_path = Path(inserter_dir)
        with (inserter_path / "inserter_config.json").open("r", encoding="utf-8") as f:
            payload = json.load(f)

        saved_model_path = payload.get("model_path")
        resolved_model_path = model_path or saved_model_path
        if not resolved_model_path:
            raise ValueError("Missing model_path. Pass one explicitly or save the inserter with model_path metadata.")
        if model_path is not None and saved_model_path and model_path != saved_model_path:
            warnings.warn(
                f"Overriding saved model_path '{saved_model_path}' with explicit '{model_path}'.",
                stacklevel=2,
            )

        inserted_model = InsertedModel(
            model_path=resolved_model_path,
            max_tokens=payload.get("max_tokens", 256),
            device=device,
        )
        inserter = cls(inserted_model=inserted_model, config=payload.get("config") or {})
        state = torch.load(
            inserter_path / payload.get("inserter_state_file", "inserter_state.pt"),
            map_location="cpu",
        )
        inserter.load_state(state)
        return inserter
