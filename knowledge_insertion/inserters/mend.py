from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, Sequence

import torch
from torch import nn

from knowledge_insertion.dataset.records import InsertCase, SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult


@dataclass
class MENDConfig:
    meta_lr: float = 1e-6
    insert_lr: float = 1e-4
    insert_lr_lr: float = 1e-4
    hidden_dim: int | None = None
    n_hidden: int = 1
    train_epochs: int = 1
    normalize: bool = True
    one_sided: bool = False
    combine: bool = True
    x_only: bool = False
    delta_only: bool = False
    act: str = "relu"
    init: str = "id"
    rank: int | None = 1920
    mlp_class: str = "IDMLP"
    shared: bool = True
    general_weight: float = 0.1
    locality_weight: float = 1.0
    max_grad_norm: float | None = 100.0
    trainable_patterns: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict | None) -> "MENDConfig":
        return cls(**dict(data or {}))


def _transform_key(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]+", "_", name)


class _LowRankLinear(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        rank: int | None,
        init: str,
        n_modes: int | None = None,
    ) -> None:
        super().__init__()
        mid_dim = input_dim if rank is None else min(rank, input_dim)
        if init == "id":
            self.u = nn.Parameter(torch.zeros(output_dim, mid_dim))
            self.v = nn.Parameter(torch.randn(mid_dim, input_dim))
        elif init in {"xavier", "xavier_uniform"}:
            self.u = nn.Parameter(torch.empty(output_dim, mid_dim))
            self.v = nn.Parameter(torch.empty(mid_dim, input_dim))
            nn.init.xavier_uniform_(self.u)
            nn.init.xavier_uniform_(self.v)
        else:
            raise ValueError(f"Unsupported MEND init: {init}")

        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.init = init
        self.input_dim = input_dim
        self.n_modes = n_modes
        if n_modes is not None:
            self.mode_shift = nn.Embedding(n_modes, output_dim)
            self.mode_scale = nn.Embedding(n_modes, output_dim)
            self.mode_shift.weight.data.zero_()
            self.mode_scale.weight.data.fill_(1.0)

    def forward(self, x: torch.Tensor, mode: int | torch.Tensor | None = None) -> torch.Tensor:
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Unexpected input shape {tuple(x.shape)} for dim {self.input_dim}.")

        pre_act = (self.u @ (self.v @ x.T)).T + self.bias
        if mode is not None:
            if self.n_modes is None:
                raise ValueError("Received mode for transform without shared modes.")
            if not isinstance(mode, torch.Tensor):
                mode = torch.tensor(mode, device=x.device)
            scale = self.mode_scale(mode)
            shift = self.mode_shift(mode)
            pre_act = pre_act * scale + shift

        activated = pre_act.clamp(min=0)
        if self.init == "id":
            return activated + x
        return activated


class _IDMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int | None,
        n_hidden: int,
        *,
        init: str,
        rank: int | None,
        n_modes: int | None = None,
        act: str = "relu",
    ) -> None:
        del hidden_dim, act
        super().__init__()
        if output_dim != input_dim:
            output_dim = input_dim
        self.layers = nn.ModuleList(
            [
                _LowRankLinear(
                    input_dim,
                    output_dim,
                    rank=rank,
                    init=init,
                    n_modes=n_modes,
                )
                for _ in range(max(n_hidden, 0) + 1)
            ]
        )

    def forward(self, x: torch.Tensor, mode: int | torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mode=mode)
        return x


class _MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int | None,
        n_hidden: int,
        *,
        init: str,
        rank: int | None,
        n_modes: int | None = None,
        act: str = "relu",
    ) -> None:
        super().__init__()
        if act != "relu":
            raise ValueError(f"Unsupported MEND activation: {act}")

        if hidden_dim is None:
            hidden_dim = output_dim * 2
        if init.startswith("id") and output_dim != input_dim:
            output_dim = input_dim

        dims = [input_dim] + [hidden_dim] * max(n_hidden, 0) + [output_dim]
        layers: list[nn.Module] = []
        for index, (current_in, current_out) in enumerate(zip(dims[:-1], dims[1:])):
            if rank is None or n_modes is not None:
                layer = nn.Linear(current_in, current_out)
                if init == "id" and current_in == current_out:
                    layer.weight.data.copy_(torch.eye(current_in))
                elif init in {"xavier", "xavier_uniform"}:
                    nn.init.xavier_uniform_(layer.weight)
                else:
                    raise ValueError(f"Unsupported MEND init: {init}")
                layer.bias.data.zero_()
                layers.append(layer)
            else:
                layers.append(
                    _LowRankLinear(
                        current_in,
                        current_out,
                        rank=rank,
                        init=init,
                        n_modes=None,
                    )
                )
            if index < len(dims) - 2:
                layers.append(nn.ReLU())

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, mode: int | torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            if isinstance(layer, _LowRankLinear):
                x = layer(x, mode=mode)
            else:
                x = layer(x)
        return x


def _mlp_cls(name: str):
    normalized = name.lower()
    if normalized == "idmlp":
        return _IDMLP
    if normalized == "mlp":
        return _MLP
    raise ValueError(f"Unsupported MEND mlp_class: {name}")


class _GradientTransform(nn.Module):
    def __init__(self, x_dim: int, delta_dim: int, cfg: MENDConfig, n_modes: int | None = None) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.delta_dim = delta_dim
        self.cfg = cfg
        self.normalize = cfg.normalize
        self.register_buffer("x_mean", torch.zeros(x_dim))
        self.register_buffer("x_std", torch.ones(x_dim))
        self.register_buffer("delta_mean", torch.zeros(delta_dim))
        self.register_buffer("delta_std", torch.ones(delta_dim))
        self.register_buffer("x_m2", torch.zeros(x_dim))
        self.register_buffer("delta_m2", torch.zeros(delta_dim))
        self.register_buffer("sample_count", torch.tensor(0, dtype=torch.long))

        if cfg.combine and (cfg.one_sided or cfg.x_only or cfg.delta_only):
            raise ValueError("MEND combine cannot be used with one-sided variants.")

        mlp_cls = _mlp_cls(cfg.mlp_class)

        def build_net(input_dim: int, output_dim: int):
            return mlp_cls(
                input_dim,
                output_dim,
                cfg.hidden_dim,
                cfg.n_hidden,
                init=cfg.init,
                rank=cfg.rank,
                n_modes=n_modes,
                act=cfg.act,
            )

        if cfg.combine:
            self.mlp = build_net(x_dim + delta_dim, x_dim + delta_dim)
        elif cfg.one_sided:
            if x_dim > delta_dim:
                self.mlp1 = None
                self.mlp2 = build_net(delta_dim, delta_dim)
            else:
                self.mlp1 = build_net(x_dim, x_dim)
                self.mlp2 = None
        elif cfg.x_only:
            self.mlp1 = build_net(x_dim, x_dim)
            self.mlp2 = None
        elif cfg.delta_only:
            self.mlp1 = None
            self.mlp2 = build_net(delta_dim, delta_dim)
        else:
            self.mlp1 = build_net(x_dim, x_dim)
            self.mlp2 = build_net(delta_dim, delta_dim)

    def _update_stats(self, x: torch.Tensor, delta: torch.Tensor) -> None:
        with torch.no_grad():
            for sample_x, sample_delta in zip(x, delta):
                self.sample_count.add_(1)
                count = int(self.sample_count.item())
                if count == 1:
                    self.x_mean.copy_(sample_x)
                    self.delta_mean.copy_(sample_delta)
                    continue

                x_delta = sample_x - self.x_mean
                self.x_mean.add_(x_delta / count)
                self.x_m2.add_(x_delta * (sample_x - self.x_mean))

                delta_delta = sample_delta - self.delta_mean
                self.delta_mean.add_(delta_delta / count)
                self.delta_m2.add_(delta_delta * (sample_delta - self.delta_mean))

            if int(self.sample_count.item()) > 1:
                denom = float(int(self.sample_count.item()) - 1)
                self.x_std.copy_((self.x_m2 / denom).sqrt().clamp_min(1e-6))
                self.delta_std.copy_((self.delta_m2 / denom).sqrt().clamp_min(1e-6))

    def forward(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        param_idx: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.reshape(-1, self.x_dim).float()
        delta = delta.reshape(-1, self.delta_dim).float()
        non_zero = (x.abs().sum(dim=-1) > 0) & (delta.abs().sum(dim=-1) > 0)
        x = x[non_zero]
        delta = delta[non_zero]
        if x.numel() == 0 or delta.numel() == 0:
            return x, delta

        if self.training:
            self._update_stats(x, delta)

        if self.normalize and int(self.sample_count.item()) > 1:
            x = (x - self.x_mean) / self.x_std.clamp_min(1e-6)
            delta = (delta - self.delta_mean) / self.delta_std.clamp_min(1e-6)

        if self.cfg.combine:
            outputs = self.mlp(torch.cat((x, delta), dim=-1), mode=param_idx)
            return outputs.split((self.x_dim, self.delta_dim), dim=-1)

        transformed_x = x if self.mlp1 is None else self.mlp1(x, mode=param_idx)
        transformed_delta = delta if self.mlp2 is None else self.mlp2(delta, mode=param_idx)
        return transformed_x, transformed_delta


class MENDInserter(BaseInserter):
    method_name = "mend"

    def __init__(self, inserted_model, config: Dict | None = None):
        super().__init__(inserted_model=inserted_model, config=config)
        self.mend_config = MENDConfig.from_dict(config)
        self.config = asdict(self.mend_config)
        self.transforms = nn.ModuleDict()
        self.parameter_keys: dict[str, str] = {}
        self.parameter_modes: dict[str, int | None] = {}
        self.insert_lrs: nn.Parameter | None = None
        self.pending_transform_state: Dict | None = None
        self.pending_insert_lrs: torch.Tensor | None = None
        self.pending_parameter_names: list[str] | None = None
        self.active_deltas: Dict[str, torch.Tensor] = {}
        self.training_mode = False
        self._train_named_params: list[tuple[str, torch.nn.Parameter]] = []
        self.optimizer: torch.optim.Optimizer | None = None
        self.insert_lr_optimizer: torch.optim.Optimizer | None = None

    def requires_grad_during_training_runs(self) -> bool:
        return True

    def is_training_method(self) -> bool:
        return True

    def training_epochs(self) -> int:
        return max(self.mend_config.train_epochs, 0)

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del train_cases, val_cases
        self.training_mode = True
        self._train_named_params = self._named_parameters()
        self._set_base_model_requires_grad(False)
        self._ensure_modules(self._train_named_params)
        self.optimizer = torch.optim.Adam(self.transforms.parameters(), lr=self.mend_config.meta_lr)
        self.insert_lr_optimizer = None
        if self.insert_lrs is not None:
            self.insert_lr_optimizer = torch.optim.Adam([self.insert_lrs], lr=self.mend_config.insert_lr_lr)
        self.clear_insertions()

    def end_training(self) -> None:
        self.clear_insertions()
        self.training_mode = False
        self.transforms.eval()
        self._train_named_params = []
        self.optimizer = None
        self.insert_lr_optimizer = None

    def _log_training_step(self, case_id: str, message: str) -> None:
        print(f"[trainer] case {case_id}: {message}", flush=True)

    def _detach_run_result_to_cpu(self, run_result):
        def _tensor_to_cpu(value):
            if value is None:
                return None
            return value.detach().to(device="cpu")

        return replace(
            run_result,
            logits=_tensor_to_cpu(run_result.logits),
            log_probs=_tensor_to_cpu(run_result.log_probs),
            labels=_tensor_to_cpu(run_result.labels),
            attention_mask=_tensor_to_cpu(run_result.attention_mask),
        )

    def _build_supervised_batch_for_training(self, records: Sequence[object], target_key: str = "target_answer"):
        requests = [self.inserted_model.record_to_request(record, target_key=target_key) for record in records]
        prompts = [item["prompt"] for item in requests]
        images = [item["image"] for item in requests]
        targets = [item["target_text"] for item in requests]

        if any(target is None for target in targets):
            raise ValueError("Missing target text for supervised batch.")

        prompt_messages = [
            self.inserted_model.build_messages(
                prompt=prompt,
                system_prompt=request.get("system_prompt"),
                image=image,
            )
            for request, prompt, image in zip(requests, prompts, images)
        ]
        full_messages = [
            self.inserted_model.build_messages(
                prompt=prompt,
                system_prompt=request.get("system_prompt"),
                image=image,
                assistant_text=target,
            )
            for request, prompt, image, target in zip(requests, prompts, images, targets)
        ]

        prompt_inputs = self.inserted_model._apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1).tolist()

        full_inputs = self.inserted_model._apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        full_inputs = self.inserted_model._move_inputs_to_model_device(full_inputs)

        labels = full_inputs["input_ids"].clone()
        pad_token_id = getattr(self.inserted_model.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        for index, prompt_length in enumerate(prompt_lengths):
            labels[index, : int(prompt_length)] = -100

        return full_inputs, labels

    def _run_supervised_training_record(
        self,
        record,
        *,
        target_key: str,
        grad_enabled: bool,
    ):
        parameter_deltas = self._runtime_parameter_deltas()
        with self._gradient_context(grad_enabled):
            inputs, labels = self._build_supervised_batch_for_training([record], target_key=target_key)
            outputs = self.inserted_model._forward_with_deltas(
                inputs,
                labels=None,
                parameter_deltas=parameter_deltas,
            )
            attention_mask = inputs["attention_mask"].to(device=outputs.logits.device, dtype=torch.float32)
        return self._finalize_run_result(
            record,
            logits=outputs.logits,
            labels=labels,
            attention_mask=attention_mask,
            text="",
            materialize_log_probs=False,
        )

    def _compute_insert_loss_for_training(
        self,
        case: InsertCase,
        *,
        parameter_deltas: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        inputs, labels = self._build_supervised_batch_for_training([case], target_key="target_answer")
        outputs = self.inserted_model._forward_with_deltas(
            inputs,
            labels=labels,
            parameter_deltas=parameter_deltas,
        )
        return outputs.loss

    def _locality_supervised_record(self, local_probe):
        prompt = self.prepare_prompt(local_probe)
        baseline_answer = self.generate(
            prompt=prompt["prompt"],
            system_prompt=prompt["system_prompt"],
            image=prompt["image"],
        )
        return replace(local_probe, expected_answer=baseline_answer)

    def train_case(self, case: SingleInsertCase) -> LossResult:
        case_id = case.insert_case.case_id
        self._log_training_step(case_id, "build locality baselines")
        self.clear_insertions()
        try:
            local_records = [
                self._locality_supervised_record(local_probe)
                for local_probe in case.local_probes
            ]
            local_baselines = [
                self._detach_run_result_to_cpu(
                    self._run_supervised_training_record(
                        local_probe,
                        target_key="expected_answer",
                        grad_enabled=False,
                    )
                )
                for local_probe in local_records
            ]
            self._log_training_step(case_id, "apply insert")
            self.insert(case.insert_case)
            training_grad_enabled = self.requires_grad_during_training_runs()
            self._log_training_step(case_id, "run general probes")
            general_runs = [
                self._run_supervised_training_record(
                    general_probe,
                    target_key="expected_answer",
                    grad_enabled=training_grad_enabled,
                )
                for general_probe in case.general_probes
            ]
            self._log_training_step(case_id, "run locality probes")
            local_runs = [
                self._run_supervised_training_record(
                    local_probe,
                    target_key="expected_answer",
                    grad_enabled=training_grad_enabled,
                )
                for local_probe in local_records
            ]
            self._log_training_step(case_id, "backward")
            losses = self.loss(
                general_runs=general_runs,
                local_runs=local_runs,
                local_baselines=local_baselines,
            )
            self.backward(losses)
            self._log_training_step(case_id, "done")
            return losses
        finally:
            self.clear_insertions()

    def _set_base_model_requires_grad(self, enabled: bool) -> None:
        for parameter in self.inserted_model.model.parameters():
            parameter.requires_grad = enabled

    @contextmanager
    def _temporarily_enable_named_params(self, named_params: Sequence[tuple[str, torch.nn.Parameter]]):
        original_states = {name: parameter.requires_grad for name, parameter in named_params}
        try:
            for _, parameter in named_params:
                parameter.requires_grad = True
            yield
        finally:
            for name, parameter in named_params:
                parameter.requires_grad = original_states[name]

    def _named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        if not self.mend_config.trainable_patterns:
            raise ValueError("MENDInserter requires non-empty trainable_patterns.")
        named_parameters = list(
            self.inserted_model.select_parameters_with_report(
                self.mend_config.trainable_patterns,
                selection_name="mend.trainable_patterns",
            ).items()
        )
        if not named_parameters:
            raise ValueError("MENDInserter did not match any trainable parameters.")
        normalized = []
        for name, parameter in named_parameters:
            if parameter.ndim != 2:
                raise ValueError(f"MEND currently expects 2D parameters, got {name} with shape {tuple(parameter.shape)}.")
            normalized.append((name, parameter))
        return normalized

    def _parameter_dims(self, parameter_name: str, parameter: torch.nn.Parameter) -> tuple[int, int]:
        module = self._resolve_module(parameter_name)
        if hasattr(module, "in_features") and hasattr(module, "out_features"):
            return int(module.in_features), int(module.out_features)
        if module.__class__.__name__ == "Conv1D" and hasattr(module, "nf"):
            return int(parameter.shape[0]), int(parameter.shape[1])
        return int(parameter.shape[1]), int(parameter.shape[0])

    def _ensure_modules(self, named_params: Sequence[tuple[str, torch.nn.Parameter]]) -> None:
        parameter_names = [name for name, _ in named_params]
        if self.pending_parameter_names is not None and parameter_names != self.pending_parameter_names:
            raise ValueError("Loaded MEND state does not match current editable parameter ordering.")

        if self.mend_config.shared:
            grouped: dict[tuple[int, int], list[tuple[str, torch.nn.Parameter]]] = {}
            for name, parameter in named_params:
                grouped.setdefault(self._parameter_dims(name, parameter), []).append((name, parameter))

            for shape, group in grouped.items():
                key = f"shared_{shape[0]}_{shape[1]}"
                if key not in self.transforms:
                    self.transforms[key] = _GradientTransform(
                        x_dim=shape[0],
                        delta_dim=shape[1],
                        cfg=self.mend_config,
                        n_modes=len(group),
                    ).to(group[0][1].device)
                for mode_index, (name, _) in enumerate(group):
                    existing_key = self.parameter_keys.get(name)
                    if existing_key is not None and existing_key != key:
                        raise ValueError(f"MEND transform key mismatch for parameter {name}.")
                    existing_mode = self.parameter_modes.get(name)
                    if existing_mode is not None and existing_mode != mode_index:
                        raise ValueError(f"MEND shared mode mismatch for parameter {name}.")
                    self.parameter_keys[name] = key
                    self.parameter_modes[name] = mode_index
        else:
            for name, parameter in named_params:
                key = self.parameter_keys.setdefault(name, _transform_key(name))
                x_dim, delta_dim = self._parameter_dims(name, parameter)
                if key not in self.transforms:
                    self.transforms[key] = _GradientTransform(
                        x_dim=x_dim,
                        delta_dim=delta_dim,
                        cfg=self.mend_config,
                    ).to(parameter.device)
                self.parameter_modes[name] = None

        if self.insert_lrs is None or self.insert_lrs.numel() != len(named_params):
            initial = torch.full((len(named_params),), self.mend_config.insert_lr, device=named_params[0][1].device)
            self.insert_lrs = nn.Parameter(initial)

        if self.pending_transform_state is not None:
            self.transforms.load_state_dict(self.pending_transform_state, strict=False)
            self.pending_transform_state = None
        if self.pending_insert_lrs is not None and self.insert_lrs is not None:
            with torch.no_grad():
                self.insert_lrs.copy_(self.pending_insert_lrs.to(self.insert_lrs.device))
            self.pending_insert_lrs = None
        self.pending_parameter_names = None
        self.transforms.train(self.training_mode)

    def outer_parameters(self):
        params = list(self.transforms.parameters())
        if self.insert_lrs is not None:
            params.append(self.insert_lrs)
        return params

    def _resolve_module(self, parameter_name: str) -> nn.Module:
        module_path = parameter_name.rsplit(".", 1)[0]
        return self.inserted_model.model.get_submodule(module_path)

    def _register_hooks(self, named_params: Sequence[tuple[str, torch.nn.Parameter]], hook_state: dict[str, dict[str, torch.Tensor]]):
        handles = []
        for name, _ in named_params:
            module = self._resolve_module(name)

            def forward_hook(_, inputs, output, *, parameter_name=name):
                if not inputs:
                    return
                hook_state.setdefault(parameter_name, {})["input"] = inputs[0].detach()

            def backward_hook(_, grad_input, grad_output, *, parameter_name=name):
                if not grad_output:
                    return
                hook_state.setdefault(parameter_name, {})["grad_output"] = grad_output[0].detach()

            handles.append(module.register_forward_hook(forward_hook))
            handles.append(module.register_full_backward_hook(backward_hook))
        return handles

    def _zero_selected_grads(self, named_params: Sequence[tuple[str, torch.nn.Parameter]]) -> None:
        for _, parameter in named_params:
            parameter.grad = None

    def _match_update_shape(self, update: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
        if update.shape == parameter.shape:
            return update
        if update.T.shape == parameter.shape:
            return update.T
        raise ValueError(f"Update shape {tuple(update.shape)} does not match parameter {tuple(parameter.shape)}.")

    def _build_deltas(
        self,
        case: InsertCase,
        named_params: Sequence[tuple[str, torch.nn.Parameter]],
        *,
        base_deltas: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        self._ensure_modules(named_params)
        hook_state: dict[str, dict[str, torch.Tensor]] = {}
        handles = self._register_hooks(named_params, hook_state)
        self._zero_selected_grads(named_params)
        try:
            with self._temporarily_enable_named_params(named_params):
                loss = self._compute_insert_loss_for_training(case, parameter_deltas=base_deltas)
                loss.backward()
        finally:
            for handle in handles:
                handle.remove()

        deltas: Dict[str, torch.Tensor] = {}
        for index, (name, parameter) in enumerate(named_params):
            captured = hook_state.get(name) or {}
            x = captured.get("input")
            delta = captured.get("grad_output")
            if x is None or delta is None:
                continue
            x = x.reshape(-1, x.shape[-1])
            delta = delta.reshape(-1, delta.shape[-1])
            transformed_x, transformed_delta = self.transforms[self.parameter_keys[name]](
                x,
                delta,
                param_idx=self.parameter_modes.get(name),
            )
            if transformed_x.numel() == 0 or transformed_delta.numel() == 0:
                continue
            update = torch.einsum("bi,bj->ji", transformed_x, transformed_delta) / max(transformed_x.shape[0], 1)
            update = self._match_update_shape(update, parameter)
            deltas[name] = self.insert_lrs[index] * update.to(device=parameter.device, dtype=parameter.dtype)

        self._zero_selected_grads(named_params)
        return deltas

    def _merge_deltas(
        self,
        base_deltas: Dict[str, torch.Tensor] | None,
        extra_deltas: Dict[str, torch.Tensor] | None,
    ) -> Dict[str, torch.Tensor]:
        merged: Dict[str, torch.Tensor] = {}
        for source in (base_deltas or {}, extra_deltas or {}):
            for name, delta in source.items():
                merged[name] = merged[name] + delta if name in merged else delta
        return merged

    def _edit_deltas(self, case: InsertCase) -> Dict[str, torch.Tensor]:
        named_params = self._train_named_params or self._named_parameters()
        base_deltas = dict(self.active_deltas)
        proposed_deltas = self._build_deltas(case, named_params, base_deltas=base_deltas)
        merged_deltas = self._merge_deltas(base_deltas, proposed_deltas)
        if self.training_mode:
            return merged_deltas
        return {name: delta.detach() for name, delta in merged_deltas.items()}

    def insert(self, case: InsertCase) -> None:
        self.active_deltas = self._edit_deltas(case)

    def _runtime_parameter_deltas(self) -> Dict[str, torch.Tensor] | None:
        return self.active_deltas or None

    def loss(
        self,
        *,
        general_runs,
        local_runs,
        local_baselines,
    ) -> LossResult:
        general_loss = self._supervised_nll(general_runs)
        locality_loss = self._locality_kl(local_runs, local_baselines)
        total_loss = (
            self.mend_config.general_weight * general_loss
            + self.mend_config.locality_weight * locality_loss
        )
        return LossResult(
            general=general_loss,
            locality=locality_loss,
            total=total_loss,
        )

    def backward(self, losses: LossResult) -> None:
        if self.optimizer is None or losses.total is None or not losses.total.requires_grad:
            return
        self.optimizer.zero_grad(set_to_none=True)
        if self.insert_lr_optimizer is not None:
            self.insert_lr_optimizer.zero_grad(set_to_none=True)
        losses.total.backward()
        if self.mend_config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.outer_parameters(), self.mend_config.max_grad_norm)
        self.optimizer.step()
        if self.insert_lr_optimizer is not None:
            self.insert_lr_optimizer.step()

    def clear_insertions(self) -> None:
        self.active_deltas = {}

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        if not self.active_deltas:
            return super().generate(prompt=prompt, system_prompt=system_prompt, image=image)
        with self.inserted_model.apply_parameter_deltas(self.active_deltas):
            return self.inserted_model.generate(prompt=prompt, system_prompt=system_prompt, image=image)

    def export_state(self) -> Dict:
        named_params = self._named_parameters()
        return {
            "mend_config": asdict(self.mend_config),
            "parameter_names": [name for name, _ in named_params],
            "parameter_keys": dict(self.parameter_keys),
            "parameter_modes": dict(self.parameter_modes),
            "transforms_state": self.transforms.state_dict(),
            "insert_lrs": None if self.insert_lrs is None else self.insert_lrs.detach().cpu(),
        }

    def load_state(self, state: Dict) -> None:
        self.mend_config = MENDConfig.from_dict(state.get("mend_config") or self.config)
        self.config = asdict(self.mend_config)
        self.parameter_keys = dict(state.get("parameter_keys") or {})
        raw_modes = state.get("parameter_modes") or {}
        self.parameter_modes = {name: (None if mode is None else int(mode)) for name, mode in raw_modes.items()}
        self.pending_parameter_names = list(state.get("parameter_names") or [])
        self.pending_transform_state = dict(state.get("transforms_state") or {})
        self.pending_insert_lrs = state.get("insert_lrs")
        self.active_deltas = {}
        self.training_mode = False
