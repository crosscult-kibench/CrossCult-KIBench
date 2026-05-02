from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, Sequence

import torch

from knowledge_insertion.dataset.records import InsertCase, SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult


@dataclass
class FineTuneConfig:
    learning_rate: float = 1e-3
    insert_steps: int = 20
    batch_size: int = 1
    weight_decay: float = 0.0
    max_grad_norm: float | None = 100.0
    trainable_patterns: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict | None) -> "FineTuneConfig":
        return cls(**dict(data or {}))


def _chunked(items: Sequence[InsertCase], size: int) -> Iterable[Sequence[InsertCase]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class FineTuneInserter(BaseInserter):
    method_name = "finetune"

    def __init__(self, inserted_model, config: Dict | None = None):
        super().__init__(inserted_model=inserted_model, config=config)
        self.ft_config = FineTuneConfig.from_dict(config)
        self.config = asdict(self.ft_config)
        self.target_parameter_names: list[str] = []
        self.active_deltas: Dict[str, torch.Tensor] = {}

    def _named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        if not self.ft_config.trainable_patterns:
            raise ValueError("FineTuneInserter requires non-empty trainable_patterns.")
        selected = self.inserted_model.select_parameters_with_report(
            self.ft_config.trainable_patterns,
            selection_name="finetune.trainable_patterns",
        )
        if not selected:
            raise ValueError("FineTuneInserter did not match any trainable parameters.")
        return list(selected.items())

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del train_cases, val_cases
        self.clear_insertions()
        self.inserted_model.model.eval()

    def end_training(self) -> None:
        self.clear_insertions()
        self.inserted_model.model.eval()

    def insert(self, case: InsertCase) -> None:
        named_params = self._named_parameters()
        self.target_parameter_names = [name for name, _ in named_params]
        if not named_params or self.ft_config.insert_steps <= 0:
            return

        residuals: dict[str, torch.nn.Parameter] = {}
        for name, parameter in named_params:
            current_delta = self.active_deltas.get(name)
            if current_delta is None:
                initial_value = torch.zeros_like(parameter, device=parameter.device, dtype=torch.float32)
            else:
                initial_value = current_delta.detach().to(device=parameter.device, dtype=torch.float32)
            residuals[name] = torch.nn.Parameter(
                initial_value.clone()
            )

        optimizer = torch.optim.Adam(
            residuals.values(),
            lr=self.ft_config.learning_rate,
            weight_decay=self.ft_config.weight_decay,
        )

        self.inserted_model.model.train()
        try:
            for _ in range(self.ft_config.insert_steps):
                for batch in _chunked([case], max(self.ft_config.batch_size, 1)):
                    optimizer.zero_grad(set_to_none=True)
                    loss = self.inserted_model.compute_insert_loss(
                        batch,
                        parameter_deltas=residuals,
                    )
                    loss.backward()
                    if self.ft_config.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(list(residuals.values()), self.ft_config.max_grad_norm)
                    optimizer.step()
        finally:
            self.inserted_model.model.eval()

        self.active_deltas = {
            name: residual.detach().to(device=parameter.device, dtype=parameter.dtype)
            for (name, parameter), residual in zip(named_params, residuals.values())
        }

    def _runtime_parameter_deltas(self) -> Dict[str, torch.Tensor] | None:
        return self.active_deltas or None

    def loss(
        self,
        *,
        general_runs,
        local_runs,
        local_baselines,
    ) -> LossResult:
        return super().loss(
            general_runs=general_runs,
            local_runs=local_runs,
            local_baselines=local_baselines,
        )

    def clear_insertions(self) -> None:
        self.active_deltas = {}

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        if not self.active_deltas:
            return super().generate(prompt=prompt, system_prompt=system_prompt, image=image)
        with self.inserted_model.apply_parameter_deltas(self.active_deltas):
            return self.inserted_model.generate(prompt=prompt, system_prompt=system_prompt, image=image)

    def export_state(self) -> Dict:
        return {
            "ft_config": asdict(self.ft_config),
            "target_parameter_names": list(self.target_parameter_names),
        }

    def load_state(self, state: Dict) -> None:
        self.ft_config = FineTuneConfig.from_dict(state.get("ft_config") or self.config)
        self.config = asdict(self.ft_config)
        self.target_parameter_names = list(state.get("target_parameter_names") or [])
        self.active_deltas = {}
        self.inserted_model.model.eval()
