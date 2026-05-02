from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Dict, Sequence

import torch
from torch import nn
from torch.nn import functional as F

try:
    from PIL import Image
except Exception:  # noqa: BLE001
    Image = None

try:
    from transformers import CLIPModel, CLIPProcessor
except Exception:  # noqa: BLE001
    CLIPModel = None
    CLIPProcessor = None

from knowledge_insertion.dataset.records import InsertCase, SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult, RunResult
from knowledge_insertion.model_loader.hf_model import InsertedModel


@dataclass
class MSCKEConfig:
    router_model_path: str = "models/clip-vit-large-patch14"
    router_lr: float = 1e-4
    replacement_model_path: str | None = None
    replacement_lr: float = 1e-5
    replacement_trainable_patterns: list[str] = field(default_factory=list)
    train_epochs: int = 1
    soft_weighting: bool = False
    decision_threshold: float = 0.5
    replacement_weight: float = 1.0
    general_cls_weight: float = 1.0
    locality_cls_weight: float = 1.0
    max_grad_norm: float | None = None

    @classmethod
    def from_dict(cls, data: Dict | None) -> "MSCKEConfig":
        payload = dict(data or {})
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in allowed})


class MSCKEInserter(BaseInserter):
    method_name = "mscke"

    def __init__(self, inserted_model, config: Dict | None = None):
        super().__init__(inserted_model=inserted_model, config=config)
        if CLIPModel is None or CLIPProcessor is None:
            raise ImportError("MSCKEInserter requires transformers with CLIPModel and CLIPProcessor.")
        self.mscke_config = MSCKEConfig.from_dict(config)
        self.config = asdict(self.mscke_config)

        router_device = self._module_device()
        self.router_model = CLIPModel.from_pretrained(self.mscke_config.router_model_path)
        self.router_processor = CLIPProcessor.from_pretrained(self.mscke_config.router_model_path)
        self.router_model.to(router_device)
        self.router_model.eval()
        for parameter in self.router_model.parameters():
            parameter.requires_grad = False

        projection_dim = int(getattr(self.router_model.config, "projection_dim"))
        router_device = torch.device(router_device)
        self.modality_gate = nn.Parameter(torch.ones(2, device=router_device))
        self.similarity_scale = nn.Parameter(torch.tensor(1.0, device=router_device))

        replacement_model_path = self.mscke_config.replacement_model_path or self.inserted_model.model_path_or_name
        self.replacement_model = InsertedModel(
            model_path=replacement_model_path,
            max_tokens=self.inserted_model.max_tokens,
            device=self.inserted_model.device,
        )
        self.route_dim = projection_dim * 2
        self.active_memory: list[dict] = []
        self.optimizer: torch.optim.Optimizer | None = None
        self._set_eval_mode()

    def training_epochs(self) -> int:
        return max(int(self.mscke_config.train_epochs), 0)

    def requires_grad_during_training_runs(self) -> bool:
        return True

    def is_training_method(self) -> bool:
        return True

    def _module_device(self) -> str:
        model_device = getattr(self.inserted_model.model, "device", None)
        if model_device is not None:
            return str(model_device)
        first_parameter = next(self.inserted_model.model.parameters(), None)
        if first_parameter is not None:
            return str(first_parameter.device)
        return "cpu"

    def _set_requires_grad(self, parameters, enabled: bool) -> None:
        for parameter in parameters:
            parameter.requires_grad = enabled

    def _black_image(self):
        if Image is None:
            raise ImportError("MSCKEInserter requires Pillow to prepare CLIP image inputs.")
        return Image.new("RGB", (224, 224), color=0)

    def _clip_text(self, request: dict) -> str:
        return self.inserted_model.request_to_text_view(
            request,
            include_target=False,
            add_generation_prompt=False,
        )

    def _replacement_cache_text(self, memory_record: dict) -> str:
        request = {
            key: value
            for key, value in memory_record.items()
            if not isinstance(value, torch.Tensor)
        }
        return self.inserted_model.request_to_text_view(
            {**request, "image": None},
            include_target=True,
            add_generation_prompt=False,
        )

    def _query_text(self, record) -> str:
        request = self._request(record, target_key=self._record_target_key(record))
        return self.inserted_model.request_to_text_view(
            {**request, "image": None},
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

    def _request(self, record, *, target_key: str) -> dict:
        if isinstance(record, dict) and "prompt" in record:
            request = dict(record)
            if "target_text" not in request:
                request["target_text"] = (
                    request.get(target_key)
                    or request.get("expected_answer")
                    or request.get("target_answer")
                    or request.get("answer")
                )
            if target_key and request.get(target_key) is None and request.get("target_text") is not None:
                request[target_key] = request["target_text"]
            request.setdefault("system_prompt", None)
            request.setdefault("image", None)
            request.setdefault("language", None)
            return request
        request = self.build_request(record, target_key=target_key)
        if target_key and request.get(target_key) is None and request.get("target_text") is not None:
            request[target_key] = request["target_text"]
        return request

    def _memory_record(self, case: InsertCase) -> dict:
        request = self._request(case, target_key="target_answer")
        text_feature, image_feature = self._encode_clip_requests([request])
        return {
            **request,
            "clip_text_feature": text_feature[0].detach().cpu(),
            "clip_image_feature": image_feature[0].detach().cpu(),
        }

    def _prepare_clip_images(self, requests: Sequence[dict]):
        images = []
        for request in requests:
            image = request.get("image")
            normalized = self.inserted_model._normalize_image_for_processor(image)
            if normalized is None:
                normalized = self._black_image()
            images.append(normalized)
        return images

    def _clip_feature_tensor(self, outputs) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return outputs.to(torch.float32)
        pooler_output = getattr(outputs, "pooler_output", None)
        if isinstance(pooler_output, torch.Tensor):
            return pooler_output.to(torch.float32)
        if isinstance(outputs, tuple):
            if len(outputs) > 1 and isinstance(outputs[1], torch.Tensor):
                return outputs[1].to(torch.float32)
            if outputs and isinstance(outputs[0], torch.Tensor):
                return outputs[0].to(torch.float32)
        raise TypeError(f"Unsupported CLIP feature output type: {type(outputs)!r}")

    def _encode_clip_requests(self, requests: Sequence[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        if not requests:
            device = self.modality_gate.device
            return (
                torch.empty((0, self.route_dim // 2), device=device),
                torch.empty((0, self.route_dim // 2), device=device),
            )
        texts = [self._clip_text(request) for request in requests]
        images = self._prepare_clip_images(requests)
        inputs = self.router_processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(self.modality_gate.device)
            for key, value in inputs.items()
        }
        with torch.no_grad():
            text_features = self._clip_feature_tensor(
                self.router_model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
            )
            image_features = self._clip_feature_tensor(
                self.router_model.get_image_features(
                    pixel_values=inputs["pixel_values"],
                )
            )
        text_features = F.normalize(text_features, dim=-1)
        image_features = F.normalize(image_features, dim=-1)
        return text_features, image_features

    def _fuse_features(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        gates = F.softplus(self.modality_gate)
        fused = torch.cat((text_features * gates[0], image_features * gates[1]), dim=-1)
        return F.normalize(fused, dim=-1)

    def _positive_scale(self) -> torch.Tensor:
        return F.softplus(self.similarity_scale)

    def _score_from_embeddings(
        self,
        query_text_features: torch.Tensor,
        query_image_features: torch.Tensor,
        memory_text_features: torch.Tensor,
        memory_image_features: torch.Tensor,
    ) -> torch.Tensor:
        if query_text_features.numel() == 0 or memory_text_features.numel() == 0:
            return torch.empty(
                (query_text_features.shape[0], memory_text_features.shape[0]),
                device=self.modality_gate.device,
            )
        query_embeddings = self._fuse_features(query_text_features, query_image_features)
        memory_embeddings = self._fuse_features(memory_text_features, memory_image_features)
        distances = torch.cdist(query_embeddings, memory_embeddings, p=2)
        return torch.exp(-distances * self._positive_scale()).clamp(1e-6, 1 - 1e-6)

    def _memory_feature_tensors(self, memories: Sequence[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        if not memories:
            empty = torch.empty((0, self.route_dim // 2), device=self.modality_gate.device)
            return empty, empty
        text_features = torch.stack(
            [memory["clip_text_feature"].to(device=self.modality_gate.device, dtype=torch.float32) for memory in memories]
        )
        image_features = torch.stack(
            [memory["clip_image_feature"].to(device=self.modality_gate.device, dtype=torch.float32) for memory in memories]
        )
        return text_features, image_features

    def _score_matrix(self, memories: Sequence[dict], records) -> torch.Tensor:
        if not memories or not records:
            return torch.empty((len(records), len(memories)), device=self.modality_gate.device)
        requests = [self._request(record, target_key=self._record_target_key(record)) for record in records]
        query_text_features, query_image_features = self._encode_clip_requests(requests)
        memory_text_features, memory_image_features = self._memory_feature_tensors(memories)
        return self._score_from_embeddings(
            query_text_features,
            query_image_features,
            memory_text_features,
            memory_image_features,
        )

    def _score_vector(self, memories: Sequence[dict], records, *, memory_indices: torch.Tensor) -> torch.Tensor:
        scores = self._score_matrix(memories, records)
        return scores.gather(1, memory_indices.unsqueeze(1)).squeeze(1)

    def _route_scores_and_indices(self, memories: Sequence[dict], records) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self._score_matrix(memories, records)
        if scores.numel() == 0:
            empty_scores = torch.empty((0,), device=self.modality_gate.device)
            empty_indices = torch.empty((0,), device=self.modality_gate.device, dtype=torch.long)
            return empty_scores, empty_indices
        route_scores, memory_indices = scores.max(dim=-1)
        return route_scores, memory_indices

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
        route_mask = weight.view(-1, 1, 1) > self.mscke_config.decision_threshold
        mixture_logits = torch.where(route_mask, replacement_logits, base_logits)
        return F.log_softmax(mixture_logits.to(torch.float32), dim=-1)

    def _align_replacement_logits(self, replacement_logits: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        if replacement_logits.size(1) != base_logits.size(1):
            replacement_logits = replacement_logits[:, -base_logits.size(1):, :]
        return replacement_logits

    def _records_with_replacement_context(self, memories: Sequence[dict], records, memory_indices: torch.Tensor):
        contextual = []
        for record, memory_index in zip(records, memory_indices.tolist()):
            request = self._request(record, target_key=self._record_target_key(record))
            contextual.append(
                {
                    "prompt": self._replacement_prompt(memories[memory_index], record),
                    "target_answer": request.get("target_text"),
                    "image": request.get("image"),
                    "language": request.get("language"),
                }
            )
        return contextual

    def _replacement_supervised_run(
        self,
        memories: Sequence[dict],
        records,
        *,
        memory_indices: torch.Tensor,
    ) -> RunResult:
        routed_records = self._records_with_replacement_context(memories, records, memory_indices)
        replacement_inputs, replacement_labels = self.replacement_model.build_supervised_batch(
            routed_records,
            target_key="target_answer",
        )
        replacement_logits = self.replacement_model._forward_with_deltas(
            replacement_inputs,
            labels=None,
        ).logits.to(torch.float32)
        return RunResult(
            logits=replacement_logits,
            log_probs=None,
            labels=replacement_labels,
        )

    def _mixed_supervised_log_probs(
        self,
        memories: Sequence[dict],
        records,
        *,
        memory_indices: torch.Tensor,
        soft_weighting: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_target_key = self._record_target_key(records[0])
        base_inputs, base_labels = self.inserted_model.build_supervised_batch(records, target_key=base_target_key)
        base_logits = self.inserted_model._forward_with_deltas(base_inputs, labels=None).logits.to(torch.float32)
        routed_records = self._records_with_replacement_context(memories, records, memory_indices)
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
        return mixed_log_probs, base_labels, weights

    def _mixed_locality_log_probs(
        self,
        memories: Sequence[dict],
        records,
        *,
        memory_indices: torch.Tensor,
        soft_weighting: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_inputs = self.inserted_model.build_prompt_batch(records)
        base_logits = self.inserted_model._forward_with_deltas(base_inputs, labels=None).logits.to(torch.float32)
        routed_prompts = []
        routed_system_prompts = []
        routed_images = []
        for record, memory_index in zip(records, memory_indices.tolist()):
            request = self._request(record, target_key=self._record_target_key(record))
            routed_prompts.append(self._replacement_prompt(memories[memory_index], record))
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
        attention_mask = base_inputs["attention_mask"].to(device=base_logits.device, dtype=torch.float32)
        return mixed_log_probs, attention_mask, weights

    def _set_eval_mode(self) -> None:
        self.router_model.eval()
        self.replacement_model.model.eval()

    def _router_parameters(self) -> list[torch.nn.Parameter]:
        return [self.modality_gate, self.similarity_scale]

    def _trainable_replacement_parameters(self) -> list[torch.nn.Parameter]:
        if not self.mscke_config.replacement_trainable_patterns:
            return list(self.replacement_model.model.parameters())
        selected = self.replacement_model.select_parameters_with_report(
            self.mscke_config.replacement_trainable_patterns,
            selection_name="mscke.replacement_trainable_patterns",
        )
        if not selected:
            raise ValueError("MSCKEInserter did not match any replacement parameters.")
        return list(selected.values())

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del train_cases, val_cases
        self.clear_insertions()
        self._set_requires_grad(self.inserted_model.model.parameters(), False)
        replacement_parameters = self._trainable_replacement_parameters()
        self._set_requires_grad(self.replacement_model.model.parameters(), False)
        self._set_requires_grad(replacement_parameters, True)
        self.replacement_model.model.train()
        parameter_groups = [
            {"params": self._router_parameters(), "lr": self.mscke_config.router_lr},
        ]
        if replacement_parameters:
            parameter_groups.append(
                {"params": replacement_parameters, "lr": self.mscke_config.replacement_lr}
            )
        self.optimizer = torch.optim.AdamW(parameter_groups)

    def end_training(self) -> None:
        self.clear_insertions()
        self.optimizer = None
        self._set_eval_mode()

    def train_case(self, case: SingleInsertCase) -> LossResult:
        self.clear_insertions()
        try:
            self.insert(case.insert_case)
            memories = list(self.active_memory)
            general_requests = [
                self._request(general_probe, target_key="expected_answer")
                for general_probe in case.general_probes
            ]
            local_requests = [
                self._request(local_probe, target_key="expected_answer")
                for local_probe in case.local_probes
            ]
            general_route_scores, general_memory_indices = self._route_scores_and_indices(memories, general_requests)
            local_route_scores, _ = self._route_scores_and_indices(memories, local_requests)
            general_replacement_runs = []
            if general_requests:
                general_replacement_runs.append(
                    self._replacement_supervised_run(
                        memories,
                        general_requests,
                        memory_indices=general_memory_indices,
                    )
                )
            losses = self.loss(
                general_replacement_runs=general_replacement_runs,
                general_router_scores=[] if general_route_scores.numel() == 0 else [general_route_scores],
                locality_router_scores=[] if local_route_scores.numel() == 0 else [local_route_scores],
            )
            self.backward(losses)
            return losses
        finally:
            self.clear_insertions()

    def insert(self, case: InsertCase) -> None:
        self.active_memory.append(self._memory_record(case))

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

        request = self._request(record, target_key=target_key or self._record_target_key(record))
        with self._gradient_context(grad_enabled):
            memories = list(self.active_memory)
            scores = self._score_matrix(memories, [request])
            _, top_indices = scores.max(dim=-1)
            memory_record = memories[int(top_indices[0].item())]
            soft_weighting = grad_enabled or self.mscke_config.soft_weighting
            if target_key is None:
                logits, attention_mask, route_scores = self._mixed_locality_log_probs(
                    memories,
                    [request],
                    memory_indices=top_indices,
                    soft_weighting=soft_weighting,
                )
                labels = None
            else:
                logits, labels, route_scores = self._mixed_supervised_log_probs(
                    memories,
                    [request],
                    memory_indices=top_indices,
                    soft_weighting=soft_weighting,
                )
                attention_mask = None

        text = ""
        route_score = route_scores[0]
        if include_text:
            text = self._generate_with_route(
                request,
                memory_record=memory_record,
                route_score=route_score,
                max_new_tokens=max_new_tokens,
            )
        return RunResult(
            text=text,
            logits=logits,
            log_probs=logits,
            labels=labels,
            attention_mask=attention_mask,
            record_id=self._record_id(record),
            role=self._record_role(record),
            data={
                "memory_index": int(top_indices[0].item()),
                "route_score": route_score,
                "route_applied": bool(route_score.detach().item() >= self.mscke_config.decision_threshold),
            },
        )

    def loss(
        self,
        *,
        general_replacement_runs,
        general_router_scores,
        locality_router_scores,
    ) -> LossResult:
        general_replacement_loss = self._supervised_nll(general_replacement_runs)
        general_router_loss = self._zero()
        if general_router_scores:
            flattened_general_scores = torch.cat([score.view(-1) for score in general_router_scores], dim=0)
            general_router_targets = torch.ones_like(flattened_general_scores)
            general_router_loss = F.binary_cross_entropy(flattened_general_scores, general_router_targets)
        locality_router_loss = self._zero()
        if locality_router_scores:
            flattened_locality_scores = torch.cat([score.view(-1) for score in locality_router_scores], dim=0)
            locality_router_targets = torch.zeros_like(flattened_locality_scores)
            locality_router_loss = F.binary_cross_entropy(flattened_locality_scores, locality_router_targets)
        router_total = general_router_loss + locality_router_loss
        total_loss = (
            self.mscke_config.replacement_weight * general_replacement_loss
            + self.mscke_config.general_cls_weight * general_router_loss
            + self.mscke_config.locality_cls_weight * locality_router_loss
        )
        return LossResult(
            general=general_replacement_loss,
            locality=locality_router_loss,
            total=total_loss,
            extras={
                "general_replacement": general_replacement_loss,
                "general_router": general_router_loss,
                "locality_router": locality_router_loss,
                "router_total": router_total,
            },
        )

    def backward(self, losses: LossResult) -> None:
        if self.optimizer is None or losses.total is None or not losses.total.requires_grad:
            return
        self.optimizer.zero_grad(set_to_none=True)
        losses.total.backward()
        if self.mscke_config.max_grad_norm is not None:
            trainable_parameters = []
            for group in self.optimizer.param_groups:
                trainable_parameters.extend(group["params"])
            torch.nn.utils.clip_grad_norm_(trainable_parameters, self.mscke_config.max_grad_norm)
        self.optimizer.step()

    def clear_insertions(self) -> None:
        self.active_memory = []

    def _route(self, request: dict):
        if not self.active_memory:
            return None, None
        with torch.no_grad():
            scores = self._score_matrix(self.active_memory, [request]).squeeze(0)
        top_index = int(scores.argmax().item())
        return self.active_memory[top_index], float(scores[top_index].item())

    def _generate_with_route(
        self,
        request: dict,
        *,
        memory_record: dict | None,
        route_score: float | torch.Tensor | None,
        max_new_tokens: int | None,
    ) -> str:
        with self._temporary_max_tokens(max_new_tokens):
            if memory_record is None or route_score is None:
                return self.inserted_model.generate(
                    prompt=request["prompt"],
                    system_prompt=request.get("system_prompt"),
                    image=request.get("image"),
                )

            route_value = float(route_score.detach().item()) if torch.is_tensor(route_score) else float(route_score)
            if route_value < self.mscke_config.decision_threshold:
                return self.inserted_model.generate(
                    prompt=request["prompt"],
                    system_prompt=request.get("system_prompt"),
                    image=request.get("image"),
                )

            original_replacement_tokens = self.replacement_model.max_tokens
            self.replacement_model.max_tokens = self.inserted_model.max_tokens
            try:
                return self.replacement_model.generate(
                    prompt=self._replacement_prompt(memory_record, request),
                    system_prompt=None,
                    image=request.get("image"),
                )
            finally:
                self.replacement_model.max_tokens = original_replacement_tokens

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        request = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "image": image,
        }
        memory_record, probability = self._route(request)
        return self._generate_with_route(
            request,
            memory_record=memory_record,
            route_score=probability,
            max_new_tokens=None,
        )

    def export_state(self) -> Dict:
        return {
            "mscke_config": asdict(self.mscke_config),
            "router_state": {
                "modality_gate": self.modality_gate.detach().cpu(),
                "similarity_scale": self.similarity_scale.detach().cpu(),
            },
            "replacement_model_state": self.replacement_model.model.state_dict(),
        }

    def load_state(self, state: Dict) -> None:
        self.mscke_config = MSCKEConfig.from_dict(state.get("mscke_config") or self.config)
        self.config = asdict(self.mscke_config)
        router_state = state.get("router_state") or {}
        modality_gate = router_state.get("modality_gate")
        if modality_gate is not None:
            with torch.no_grad():
                self.modality_gate.copy_(modality_gate.to(self.modality_gate.device))
        similarity_scale = router_state.get("similarity_scale")
        if similarity_scale is not None:
            with torch.no_grad():
                self.similarity_scale.copy_(similarity_scale.to(self.similarity_scale.device))
        self.replacement_model.model.load_state_dict(state.get("replacement_model_state") or {}, strict=False)
        self.clear_insertions()
        self._set_eval_mode()
