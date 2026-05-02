from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Dict, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from knowledge_insertion.dataset.records import InsertCase, SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult, RunResult
from knowledge_insertion.model_loader.hf_model import InsertedModel
from knowledge_insertion.model_loader.text_encoder import TextEncoder, TextEncoderConfig


@dataclass
class SERACConfig:
    router_lr: float = 1e-4
    replacement_lr: float = 1e-5
    replacement_steps: int = 1
    train_replacement: bool = True
    soft_weighting: bool = True
    general_weight: float = 1.0
    locality_weight: float = 1.0
    decision_threshold: float = 0.5
    router_init_scale: float = 1.0
    replacement_model_path: str | None = None
    replacement_trainable_patterns: list[str] = field(default_factory=list)
    text_encoder: dict | None = None
    router_hidden_dim: int = 256

    @classmethod
    def from_dict(cls, data: Dict | None) -> "SERACConfig":
        payload = dict(data or {})
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in allowed})


class SERACInserter(BaseInserter):
    method_name = "serac"

    def __init__(self, inserted_model, config: Dict | None = None):
        super().__init__(inserted_model=inserted_model, config=config)
        self.serac_config = SERACConfig.from_dict(config)
        self.text_encoder_config = TextEncoderConfig.from_dict(self.serac_config.text_encoder)
        encoder_device = str(self.inserted_model.model.device)
        self.router_encoder = TextEncoder(self.text_encoder_config, device=encoder_device, trainable=True)
        self.router_scale = nn.Parameter(
            torch.tensor(self.serac_config.router_init_scale, device=encoder_device)
        )
        replacement_model_path = self.serac_config.replacement_model_path or self.inserted_model.model_path_or_name
        self.replacement_model = InsertedModel(
            model_path=replacement_model_path,
            max_tokens=self.inserted_model.max_tokens,
            device=self.inserted_model.device,
        )
        self.config = {
            **asdict(self.serac_config),
            "text_encoder": asdict(self.text_encoder_config),
        }
        self.active_memory: list[dict] = []
        self.active_embeddings: torch.Tensor | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self._set_eval_mode()

    def requires_grad_during_training_runs(self) -> bool:
        return True

    def is_training_method(self) -> bool:
        return True

    def _set_requires_grad(self, parameters, enabled: bool) -> None:
        for parameter in parameters:
            parameter.requires_grad = enabled

    def _trainable_replacement_parameters(self) -> list[torch.nn.Parameter]:
        if not self.serac_config.train_replacement:
            return []
        if not self.serac_config.replacement_trainable_patterns:
            return list(self.replacement_model.model.parameters())
        selected = self.replacement_model.select_parameters_with_report(
            self.serac_config.replacement_trainable_patterns,
            selection_name="serac.replacement_trainable_patterns",
        )
        if not selected:
            raise ValueError("SERACInserter did not match any replacement parameters.")
        return list(selected.values())

    def _configure_training_requires_grad(self) -> list[torch.nn.Parameter]:
        self._set_requires_grad(self.inserted_model.model.parameters(), False)
        self._set_requires_grad(self.router_encoder.model.parameters(), True)
        replacement_parameters = self._trainable_replacement_parameters()
        self._set_requires_grad(self.replacement_model.model.parameters(), False)
        self._set_requires_grad(replacement_parameters, True)
        return replacement_parameters

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del train_cases, val_cases
        self.clear_insertions()
        self.router_encoder.model.train()
        replacement_parameters = self._configure_training_requires_grad()
        if self.serac_config.train_replacement:
            self.replacement_model.model.train()
        else:
            self.replacement_model.model.eval()
        parameter_groups = [
            {"params": self._router_parameters(), "lr": self.serac_config.router_lr},
        ]
        if replacement_parameters:
            parameter_groups.append(
                {"params": replacement_parameters, "lr": self.serac_config.replacement_lr}
            )
        self.optimizer = torch.optim.AdamW(parameter_groups)

    def end_training(self) -> None:
        self.clear_insertions()
        self.optimizer = None
        self._set_eval_mode()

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

    def train_case(self, case: SingleInsertCase) -> LossResult:
        case_id = case.insert_case.case_id
        self.clear_insertions()
        try:
            self._log_training_step(case_id, "build locality baselines")
            local_baselines = [
                self._detach_run_result_to_cpu(
                    self.run(
                        local_probe,
                        target_key=None,
                        include_text=False,
                        grad_enabled=False,
                    )
                )
                for local_probe in case.local_probes
            ]
            self._log_training_step(case_id, "apply insert")
            self.insert(case.insert_case)
            training_grad_enabled = self.requires_grad_during_training_runs()
            self._log_training_step(case_id, "run general probes")
            general_runs = [
                self.run(
                    general_probe,
                    target_key="expected_answer",
                    include_text=False,
                    grad_enabled=training_grad_enabled,
                )
                for general_probe in case.general_probes
            ]
            self._log_training_step(case_id, "run locality probes")
            local_runs = [
                self.run(
                    local_probe,
                    target_key=None,
                    include_text=False,
                    grad_enabled=training_grad_enabled,
                )
                for local_probe in case.local_probes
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

    def _memory_record(self, case: InsertCase) -> dict:
        request = self.build_request(case)
        request.pop("image", None)
        return request

    def _router_cache_text(self, memory_record: dict) -> str:
        return self.inserted_model.request_to_text_view(
            {**memory_record, "image": None},
            include_target=False,
            add_generation_prompt=False,
        )

    def _replacement_cache_text(self, memory_record: dict) -> str:
        return self.inserted_model.request_to_text_view(
            {**memory_record, "image": None},
            include_target=True,
            add_generation_prompt=False,
        )

    def _query_text(self, record) -> str:
        return self.inserted_model.request_to_text_view(
            {**self.build_request(record, target_key="expected_answer"), "image": None},
            include_target=False,
            add_generation_prompt=False,
        )

    def _replacement_prompt(self, memory_record: dict, record) -> str:
        return f"{self._replacement_cache_text(memory_record)}\n\n{self._query_text(record)}"

    def _record_target_key(self, record) -> str:
        if isinstance(record, InsertCase):
            return "target_answer"
        if isinstance(record, dict):
            return "expected_answer" if "expected_answer" in record else "target_answer"
        return "expected_answer" if hasattr(record, "expected_answer") else "target_answer"

    def _records_with_replacement_context(self, memory_record: dict, records):
        contextual = []
        for record in records:
            request = self.build_request(record, target_key=self._record_target_key(record))
            contextual.append(
                {
                    "prompt": self._replacement_prompt(memory_record, record),
                    "target_answer": request.get("target_text"),
                    "image": request.get("image"),
                    "language": request.get("language"),
                }
            )
        return contextual

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        return self.router_encoder(texts)

    def _router_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.router_encoder.model.parameters()) + [self.router_scale]

    def _positive_scale(self) -> torch.Tensor:
        return F.softplus(self.router_scale)

    def _similarity_scores(self, query_embeddings: torch.Tensor, memory_embeddings: torch.Tensor) -> torch.Tensor:
        if query_embeddings.numel() == 0 or memory_embeddings.numel() == 0:
            return torch.empty(
                (query_embeddings.shape[0], memory_embeddings.shape[0]),
                device=query_embeddings.device,
            )
        distances = torch.cdist(query_embeddings, memory_embeddings, p=2)
        return torch.exp(-distances * self._positive_scale()).clamp(max=1.0)

    def _set_eval_mode(self) -> None:
        self.router_encoder.model.eval()
        self.replacement_model.model.eval()

    def _refresh_active_embeddings(self) -> None:
        if not self.active_memory:
            self.active_embeddings = None
            return
        was_training = self.router_encoder.model.training
        self.router_encoder.model.eval()
        with torch.no_grad():
            self.active_embeddings = self._encode_texts(
                [self._router_cache_text(record) for record in self.active_memory]
            ).detach().cpu()
        self.router_encoder.model.train(was_training)

    def _add_memory(self, case: InsertCase) -> None:
        self.active_memory.append(self._memory_record(case))
        self._refresh_active_embeddings()

    def _score_matrix(self, memories: list[dict], records) -> torch.Tensor:
        if not memories or not records:
            return torch.empty((len(records), len(memories)), device=self.router_scale.device)

        memory_embeddings = self._encode_texts([self._router_cache_text(memory) for memory in memories])
        query_embeddings = self._encode_texts([self._query_text(record) for record in records])
        return self._similarity_scores(query_embeddings, memory_embeddings).clamp(1e-6, 1 - 1e-6)

    def _mixture_log_probs(
        self,
        base_logits: torch.Tensor,
        replacement_logits: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        base_probs = F.softmax(base_logits, dim=-1)
        replacement_probs = F.softmax(replacement_logits, dim=-1)
        mixed_probs = (1 - weight) * base_probs + weight * replacement_probs
        return torch.log(mixed_probs.clamp_min(1e-8))

    def _hard_mixture_log_probs(
        self,
        base_logits: torch.Tensor,
        replacement_logits: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        route_mask = weight.view(-1, 1, 1) > self.serac_config.decision_threshold
        mixture_logits = torch.where(route_mask, replacement_logits, base_logits)
        return F.log_softmax(mixture_logits.to(torch.float32), dim=-1)

    def _align_replacement_logits(
        self,
        replacement_logits: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> torch.Tensor:
        if replacement_logits.size(1) != base_logits.size(1):
            replacement_logits = replacement_logits[:, -base_logits.size(1):, :]
        return replacement_logits

    def _score_vector(
        self,
        memories: list[dict],
        records,
        *,
        memory_indices: torch.Tensor,
    ) -> torch.Tensor:
        scores = self._score_matrix(memories, records)
        return scores.gather(1, memory_indices.unsqueeze(1)).squeeze(1)

    def _mixed_supervised_log_probs(
        self,
        memories: list[dict],
        records,
        *,
        memory_indices: torch.Tensor,
        soft_weighting: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_target_key = self._record_target_key(records[0])
        base_inputs, base_labels = self.inserted_model.build_supervised_batch(records, target_key=base_target_key)
        base_logits = self.inserted_model._forward_with_deltas(base_inputs, labels=None).logits.to(torch.float32)
        routed_records = [
            self._records_with_replacement_context(memories[memory_index], [record])[0]
            for record, memory_index in zip(records, memory_indices.tolist())
        ]
        replacement_inputs, _ = self.replacement_model.build_supervised_batch(
            routed_records,
            target_key="target_answer",
        )
        replacement_logits = self.replacement_model._forward_with_deltas(
            replacement_inputs,
            labels=None,
        ).logits.to(torch.float32)
        replacement_logits = self._align_replacement_logits(replacement_logits, base_logits)
        weights = self._score_vector(memories, records, memory_indices=memory_indices).to(
            device=base_logits.device,
            dtype=base_logits.dtype,
        )
        if soft_weighting:
            mixed_log_probs = self._mixture_log_probs(base_logits, replacement_logits, weights.view(-1, 1, 1))
        else:
            mixed_log_probs = self._hard_mixture_log_probs(base_logits, replacement_logits, weights)
        return mixed_log_probs, base_labels

    def _mixed_locality_log_probs(
        self,
        memories: list[dict],
        records,
        *,
        memory_indices: torch.Tensor,
        soft_weighting: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_inputs = self.inserted_model.build_prompt_batch(records)
        base_logits = self.inserted_model._forward_with_deltas(base_inputs, labels=None).logits.to(torch.float32)
        routed_prompts = []
        routed_system_prompts = []
        routed_images = []
        for record, memory_index in zip(records, memory_indices.tolist()):
            request = self.build_request(record, target_key=self._record_target_key(record))
            routed_prompts.append(self._replacement_prompt(memories[memory_index], request))
            routed_system_prompts.append(request.get("system_prompt"))
            routed_images.append(request.get("image"))
        replacement_inputs = self.replacement_model.prepare_generation_inputs(
            prompts=routed_prompts,
            system_prompts=routed_system_prompts,
            images=routed_images,
            add_generation_prompt=True,
            padding=True,
        )
        replacement_logits = self.replacement_model._forward_with_deltas(
            replacement_inputs,
            labels=None,
        ).logits.to(torch.float32)
        replacement_logits = self._align_replacement_logits(replacement_logits, base_logits)
        weights = self._score_vector(memories, records, memory_indices=memory_indices).to(
            device=base_logits.device,
            dtype=base_logits.dtype,
        )
        if soft_weighting:
            mixed_log_probs = self._mixture_log_probs(base_logits, replacement_logits, weights.view(-1, 1, 1))
        else:
            mixed_log_probs = self._hard_mixture_log_probs(base_logits, replacement_logits, weights)
        mask = base_inputs["attention_mask"].to(device=base_logits.device, dtype=torch.float32)
        return mixed_log_probs, mask

    def insert(self, case: InsertCase) -> None:
        self._add_memory(case)

    def run(
        self,
        record,
        *,
        target_key: str | None = None,
        max_new_tokens: int | None = None,
        include_text: bool = True,
        grad_enabled: bool = False,
        materialize_log_probs: bool = False,
    ) -> RunResult:
        if not self.active_memory:
            return super().run(
                record,
                target_key=target_key,
                max_new_tokens=max_new_tokens,
                include_text=include_text,
                grad_enabled=grad_enabled,
                materialize_log_probs=materialize_log_probs,
            )

        with self._gradient_context(grad_enabled):
            memories = list(self.active_memory)
            scores = self._score_matrix(memories, [record])
            _, top_indices = scores.max(dim=-1)
            soft_weighting = grad_enabled or self.serac_config.soft_weighting
            if target_key is None:
                logits, attention_mask = self._mixed_locality_log_probs(
                    memories,
                    [record],
                    memory_indices=top_indices,
                    soft_weighting=soft_weighting,
                )
                labels = None
            else:
                logits, labels = self._mixed_supervised_log_probs(
                    memories,
                    [record],
                    memory_indices=top_indices,
                    soft_weighting=soft_weighting,
                )
                attention_mask = None

        text = self._generate_text(
            record,
            max_new_tokens=max_new_tokens,
            include_text=include_text,
        )
        return RunResult(
            text=text,
            logits=logits,
            log_probs=logits,
            labels=labels,
            attention_mask=attention_mask,
            record_id=self._record_id(record),
            role=self._record_role(record),
            data={"memory_index": int(top_indices[0].item())},
        )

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
            self.serac_config.general_weight * general_loss
            + self.serac_config.locality_weight * locality_loss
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
        losses.total.backward()
        self.optimizer.step()

    def clear_insertions(self) -> None:
        self.active_memory = []
        self.active_embeddings = None

    def _route(self, request: dict):
        if not self.active_memory or self.active_embeddings is None:
            return None, None

        query_text = self.inserted_model.request_to_text_view(
            request,
            include_target=False,
            add_generation_prompt=False,
        )
        encoder_device = self.router_scale.device
        self.router_encoder.model.eval()
        with torch.no_grad():
            query_embedding = self._encode_texts([query_text]).to(encoder_device)
            memory_embeddings = self.active_embeddings.to(encoder_device)
            scores = self._similarity_scores(query_embedding, memory_embeddings).squeeze(0)
            top_index = scores.argmax().item()
            return self.active_memory[top_index], float(scores[top_index].item())

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        request = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "image": image,
        }
        memory_record, probability = self._route(request)
        if memory_record is None or probability is None or probability < self.serac_config.decision_threshold:
            return self.inserted_model.generate(prompt=prompt, system_prompt=system_prompt, image=image)

        self.replacement_model.max_tokens = self.inserted_model.max_tokens
        return self.replacement_model.generate(
            prompt=self._replacement_prompt(memory_record, request),
            system_prompt=None,
            image=image,
        )

    def export_state(self) -> Dict:
        return {
            "serac_config": asdict(self.serac_config),
            "text_encoder_config": asdict(self.text_encoder_config),
            "router_encoder_state": self.router_encoder.model.state_dict(),
            "router_scale": self.router_scale.detach().cpu(),
            "replacement_model_state": self.replacement_model.model.state_dict(),
        }

    def load_state(self, state: Dict) -> None:
        self.serac_config = SERACConfig.from_dict(state.get("serac_config") or self.config)
        self.text_encoder_config = TextEncoderConfig.from_dict(
            state.get("text_encoder_config") or self.serac_config.text_encoder
        )
        self.config = {
            **asdict(self.serac_config),
            "text_encoder": asdict(self.text_encoder_config),
        }
        encoder_device = str(self.inserted_model.model.device)
        self.router_encoder = TextEncoder(self.text_encoder_config, device=encoder_device, trainable=True)
        self.router_scale = nn.Parameter(
            torch.tensor(self.serac_config.router_init_scale, device=encoder_device)
        )
        self.router_encoder.model.load_state_dict(state.get("router_encoder_state") or {}, strict=False)
        router_scale = state.get("router_scale")
        if router_scale is not None:
            with torch.no_grad():
                self.router_scale.copy_(router_scale.to(self.router_scale.device))
        self.replacement_model.model.load_state_dict(state.get("replacement_model_state") or {}, strict=False)
        self.clear_insertions()
        self._set_eval_mode()
