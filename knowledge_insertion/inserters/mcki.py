"""Canonical released MCKI implementation."""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from knowledge_insertion.dataset.records import InsertCase, SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult, RunResult
from knowledge_insertion.model_loader.hf_model import InsertedModel


@dataclass
class _MCKISlot:
    case_id: str | None
    router_key: torch.Tensor
    reference_question: str
    reference_answer: str
    reference_image: Any | None


@dataclass
class _MCKIRouteBundle:
    prompt: str
    system_prompt: str | None
    image: str | None
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    full_prompt_logits: torch.Tensor
    full_past_key_values: Any
    query_router_key: torch.Tensor
    query_text_norm: float
    query_vis_norm: float


@dataclass
class MCKIConfig:
    train_epochs: int = 1
    route_dim: int = 1024
    router_lr: float = 1e-3
    router_weight_decay: float = 0.0
    router_logit_scale: float = 20.0
    router_neg_weight: float = 1.0
    router_cross_scenario_weight: float = 1.5
    router_threshold_init: float = 0.5

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | None) -> "MCKIConfig":
        payload = dict(data or {})
        allowed = {item.name for item in fields(cls)}
        unexpected = sorted(str(key) for key in payload if key not in allowed)
        if unexpected:
            raise ValueError(f"mcki does not accept config keys: {', '.join(unexpected)}")
        return cls(**payload)


class MCKIInserter(BaseInserter):
    method_name = "mcki"

    def __init__(self, inserted_model: InsertedModel, config: Dict[str, Any] | None = None):
        super().__init__(inserted_model=inserted_model, config=config)
        self.mcki_config = MCKIConfig.from_dict(config)
        self.config = asdict(self.mcki_config)

        for parameter in self.inserted_model.model.parameters():
            parameter.requires_grad = False
        self.inserted_model.model.eval()

        self.hidden_size = int(self.inserted_model.language_hidden_size())
        route_device = self._model_device()
        self.router_text_norm = nn.LayerNorm(self.hidden_size).to(device=route_device, dtype=torch.float32)
        self.router_vis_norm = nn.LayerNorm(self.hidden_size).to(device=route_device, dtype=torch.float32)
        self.router_text_proj = nn.Linear(self.hidden_size, int(self.mcki_config.route_dim), bias=False).to(
            device=route_device,
            dtype=torch.float32,
        )
        self.router_vis_proj = nn.Linear(self.hidden_size, int(self.mcki_config.route_dim), bias=False).to(
            device=route_device,
            dtype=torch.float32,
        )
        self.router_fuse_proj = nn.Linear(
            int(self.mcki_config.route_dim) * 2,
            int(self.mcki_config.route_dim),
            bias=False,
        ).to(
            device=route_device,
            dtype=torch.float32,
        )
        self.router_threshold = float(self.mcki_config.router_threshold_init)

        self.active_slots: list[_MCKISlot] = []
        self._router_optimizer: torch.optim.Optimizer | None = None
        self._router_calibration_cases: list[SingleInsertCase] = []

    def _model_device(self) -> torch.device:
        return next(self.inserted_model.model.parameters()).device

    def _zero_router_state(self) -> torch.Tensor:
        return torch.zeros(self.hidden_size, device=self._model_device(), dtype=torch.float32)

    def _router_parameters(self) -> list[nn.Parameter]:
        return list(self.router_text_norm.parameters()) + list(self.router_vis_norm.parameters()) + list(
            self.router_text_proj.parameters()
        ) + list(self.router_vis_proj.parameters()) + list(self.router_fuse_proj.parameters())

    def training_epochs(self) -> int:
        return int(self.mcki_config.train_epochs)

    def requires_grad_during_training_runs(self) -> bool:
        return True

    def is_training_method(self) -> bool:
        return True

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del val_cases
        self.clear_insertions()
        self._router_calibration_cases = list(train_cases)
        self._router_optimizer = torch.optim.AdamW(
            self._router_parameters(),
            lr=float(self.mcki_config.router_lr),
            weight_decay=float(self.mcki_config.router_weight_decay),
        )
        self.router_text_norm.train()
        self.router_vis_norm.train()
        self.router_text_proj.train()
        self.router_vis_proj.train()
        self.router_fuse_proj.train()

    def end_training(self) -> None:
        self._calibrate_router_threshold()
        self._router_optimizer = None
        self._router_calibration_cases = []
        self.router_text_norm.eval()
        self.router_vis_norm.eval()
        self.router_text_proj.eval()
        self.router_vis_proj.eval()
        self.router_fuse_proj.eval()
        self.clear_insertions()
        self.inserted_model.model.eval()

    def clear_insertions(self) -> None:
        self.active_slots = []

    def _normalize_prompt_text(self, text: str | None) -> str:
        return " ".join((text or "").split())

    def _find_subsequence_positions(self, sequence_ids: torch.Tensor, sub_ids: torch.Tensor) -> torch.Tensor | None:
        if sub_ids.numel() == 0 or sequence_ids.numel() < sub_ids.numel():
            return None
        matched_start = None
        for start in range(int(sequence_ids.numel() - sub_ids.numel() + 1)):
            if torch.equal(sequence_ids[start : start + sub_ids.numel()], sub_ids):
                matched_start = start
        if matched_start is None:
            return None
        return torch.arange(
            matched_start,
            matched_start + sub_ids.numel(),
            device=sequence_ids.device,
            dtype=torch.long,
        )

    def _question_token_ids(self, question_text: str) -> torch.Tensor:
        token_ids = self.inserted_model.processor.tokenizer(
            question_text,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        return torch.tensor(token_ids, device=self._model_device(), dtype=torch.long)

    def _question_positions_from_prompt(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        question_text: str,
    ) -> torch.Tensor:
        prompt_len = int(attention_mask[0].sum().item())
        sequence_ids = input_ids[0, :prompt_len]
        question_ids = self._question_token_ids(question_text)
        if question_ids.numel() == 0:
            raise RuntimeError("mcki failed to tokenize the question into prompt tokens.")
        positions = self._find_subsequence_positions(sequence_ids, question_ids)
        if positions is None or positions.numel() == 0:
            raise RuntimeError("mcki failed to locate the question span in the prompt.")
        return positions

    def _encode_router_text(self, text_states: torch.Tensor) -> torch.Tensor:
        squeeze = text_states.dim() == 1
        if squeeze:
            text_states = text_states.unsqueeze(0)
        text_states = text_states.to(device=self._model_device(), dtype=torch.float32)
        encoded = self.router_text_proj(self.router_text_norm(text_states))
        encoded = F.normalize(encoded, dim=-1, eps=1e-6)
        return encoded[0] if squeeze else encoded

    def _encode_router_vis(self, vis_states: torch.Tensor) -> torch.Tensor:
        squeeze = vis_states.dim() == 1
        if squeeze:
            vis_states = vis_states.unsqueeze(0)
        vis_states = vis_states.to(device=self._model_device(), dtype=torch.float32)
        encoded = self.router_vis_proj(self.router_vis_norm(vis_states))
        encoded = F.normalize(encoded, dim=-1, eps=1e-6)
        return encoded[0] if squeeze else encoded

    def _combine_router_keys(self, text_key: torch.Tensor, vis_key: torch.Tensor) -> torch.Tensor:
        squeeze = text_key.dim() == 1
        if squeeze:
            text_key = text_key.unsqueeze(0)
            vis_key = vis_key.unsqueeze(0)
        combined = self.router_fuse_proj(torch.cat([text_key, vis_key], dim=-1))
        combined = F.normalize(combined, dim=-1, eps=1e-6)
        return combined[0] if squeeze else combined

    def _encode_router_key(self, text_states: torch.Tensor, vis_states: torch.Tensor) -> torch.Tensor:
        text_key = self._encode_router_text(text_states)
        vis_key = self._encode_router_vis(vis_states)
        return self._combine_router_keys(text_key, vis_key)

    def _router_scores_from_keys(self, *, query_keys: torch.Tensor, slot_keys: torch.Tensor) -> torch.Tensor:
        if query_keys.dim() == 1:
            query_keys = query_keys.unsqueeze(0)
        if slot_keys.dim() == 1:
            slot_keys = slot_keys.unsqueeze(0)
        return (query_keys @ slot_keys.transpose(0, 1)).clamp(min=-1.0, max=1.0)

    def _router_negative_weight_for_role(self, role: str | None) -> float:
        if role == "cross_scenario_locality":
            return float(self.mcki_config.router_cross_scenario_weight)
        return 1.0

    def _build_route_bundle(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        image: str | None,
    ) -> _MCKIRouteBundle:
        messages = self.inserted_model.build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            image=image,
        )
        inputs = self.inserted_model.mcki_prepare_generation_inputs_from_messages(
            messages,
            padding=False,
            add_generation_prompt=True,
        )
        full_outputs, last_hidden = self._mcki_forward_cached_with_last_hidden(inputs)
        text_state, vis_state = self._router_states_from_prefill(
            inputs=inputs,
            question_text=prompt,
            last_hidden=last_hidden,
        )
        query_key = self._encode_router_key(text_state, vis_state).detach()

        return _MCKIRouteBundle(
            prompt=prompt,
            system_prompt=system_prompt,
            image=image,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            full_prompt_logits=full_outputs.logits[:, -1:, :].to(torch.float32),
            full_past_key_values=full_outputs.past_key_values,
            query_router_key=query_key,
            query_text_norm=float(text_state.norm().item()),
            query_vis_norm=float(vis_state.norm().item()),
        )

    def _extract_router_states_from_request(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        image: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        messages = self.inserted_model.build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            image=image,
        )
        inputs = self.inserted_model.mcki_prepare_generation_inputs_from_messages(
            messages,
            padding=False,
            add_generation_prompt=True,
        )
        _full_outputs, last_hidden = self._mcki_forward_cached_with_last_hidden(inputs)
        return self._router_states_from_prefill(
            inputs=inputs,
            question_text=prompt,
            last_hidden=last_hidden,
        )

    def _router_states_from_prefill(
        self,
        *,
        inputs,
        question_text: str,
        last_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_len = int(inputs["attention_mask"][0].sum().item())

        question_positions = self._question_positions_from_prompt(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            question_text=question_text,
        ).to(device=last_hidden.device)
        text_state = last_hidden[0, question_positions, :].mean(dim=0)

        visual_mask_bool, _ = self.inserted_model.multimodal_token_masks(
            inputs.get("input_ids"),
            inputs.get("attention_mask"),
        )
        if visual_mask_bool is None:
            raise RuntimeError("mcki failed to locate visual tokens in the route prompt.")
        visual_positions = torch.where(visual_mask_bool[0, :prompt_len])[0].to(device=last_hidden.device)
        if visual_positions.numel() == 0:
            raise RuntimeError("mcki found no visual positions in the route prompt.")
        vis_state = last_hidden[0, visual_positions, :].mean(dim=0)
        return text_state.to(torch.float32), vis_state.to(torch.float32)

    def _mcki_forward_cached_with_last_hidden(self, inputs):
        plan = self.inserted_model._last_hidden_extraction_plan()
        if plan["mode"] != "hook":
            raise RuntimeError(f"Unsupported last-hidden extraction mode: {plan['mode']}.")
        hook_module = self.inserted_model.model.get_submodule(plan["module_name"])
        captured: dict[str, torch.Tensor] = {}

        def _capture_hidden(_, __, output):
            hidden = self.inserted_model._last_hidden_from_output(output)
            if hidden is not None:
                captured["hidden"] = hidden

        handle = hook_module.register_forward_hook(_capture_hidden)
        try:
            with torch.no_grad():
                full_outputs = self.inserted_model.mcki_forward_cached(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    pixel_values=inputs.get("pixel_values"),
                    pixel_values_videos=inputs.get("pixel_values_videos"),
                    image_grid_thw=inputs.get("image_grid_thw"),
                    video_grid_thw=inputs.get("video_grid_thw"),
                    mm_token_type_ids=inputs.get("mm_token_type_ids"),
                    position_ids=inputs.get("position_ids"),
                )
        finally:
            handle.remove()

        last_hidden = captured.get("hidden")
        if last_hidden is None:
            raise RuntimeError("mcki failed to capture last hidden state during cached route prefill.")
        return full_outputs, last_hidden.to(torch.float32)

    def _extract_router_states_from_record(self, record) -> tuple[torch.Tensor, torch.Tensor]:
        request = self.build_request(record, target_key="target_answer")
        return self._extract_router_states_from_request(
            prompt=request["prompt"],
            system_prompt=request.get("system_prompt"),
            image=request.get("image"),
        )

    def _stack_router_states(self, records: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        if not records:
            empty = torch.zeros((0, self.hidden_size), device=self._model_device(), dtype=torch.float32)
            return empty, empty
        text_states = []
        vis_states = []
        for record in records:
            text_state, vis_state = self._extract_router_states_from_record(record)
            text_states.append(text_state)
            vis_states.append(vis_state)
        return torch.stack(text_states, dim=0), torch.stack(vis_states, dim=0)

    def _build_slot_text(self, *, question: str, answer: str) -> str:
        normalized_question = self._normalize_prompt_text(question)
        normalized_answer = self._normalize_prompt_text(answer)
        return (
            "Reference case:\n"
            "The full reference image is inserted before the current question.\n"
            f"Question: {normalized_question}\n"
            f"Answer: {normalized_answer}\n\n"
            "Use the full reference image and answer as guidance for the current question. "
            "Keep the same level of acceptance, frequency, or politeness as the reference answer. "
            "Answer the current question directly in one sentence.\n"
        )

    def _build_positive_messages(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        image: str | None,
        slot: _MCKISlot,
    ):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})

        content = []
        if slot.reference_image is not None:
            content.append({"type": "image", "image": slot.reference_image})
        content.append(
            {
                "type": "text",
                "text": (
                    "Reference:\n"
                    f"{self._build_slot_text(question=slot.reference_question, answer=slot.reference_answer).strip()}\n"
                    "Answer similarly:"
                ),
            }
        )
        if image is not None:
            content.append(
                {
                    "type": "image",
                    "image": self.inserted_model._normalize_image_for_processor(image),
                }
            )
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        return messages

    def _active_slot_keys(self) -> torch.Tensor:
        if not self.active_slots:
            return torch.zeros((0, int(self.mcki_config.route_dim)), device=self._model_device(), dtype=torch.float32)
        return torch.stack([slot.router_key for slot in self.active_slots], dim=0)

    def _route_from_query_key(self, query_key: torch.Tensor) -> dict[str, Any]:
        if not self.active_slots:
            return {
                "activated": False,
                "matched_case_id": None,
                "route_score": None,
                "raw_route_score": None,
                "top1_index": None,
                "top1_case_id": None,
                "memory_size": 0,
                "slot": None,
            }
        slot_keys = self._active_slot_keys()
        raw_scores = self._router_scores_from_keys(query_keys=query_key, slot_keys=slot_keys)[0]
        top1_score, top1_index = torch.max(raw_scores, dim=0)
        matched_slot = self.active_slots[int(top1_index.item())]
        activated = bool(float(top1_score.item()) >= float(self.router_threshold))
        return {
            "activated": activated,
            "matched_case_id": matched_slot.case_id if activated else None,
            "route_score": float(top1_score.item()),
            "raw_route_score": float(top1_score.item()),
            "top1_index": int(top1_index.item()),
            "top1_case_id": matched_slot.case_id,
            "memory_size": len(self.active_slots),
            "slot": matched_slot if activated else None,
        }

    def route_record(self, record) -> dict[str, Any]:
        if not self.active_slots:
            return {
                "activated": False,
                "matched_case_id": None,
                "route_score": None,
                "raw_route_score": None,
                "top1_index": None,
                "top1_case_id": None,
                "memory_size": 0,
            }
        request = self.build_request(record, target_key="target_answer")
        bundle = self._build_route_bundle(
            prompt=request["prompt"],
            system_prompt=request.get("system_prompt"),
            image=request.get("image"),
        )
        route = self._route_from_query_key(bundle.query_router_key)
        route.pop("slot", None)
        route["query_text_norm"] = bundle.query_text_norm
        route["query_vis_norm"] = bundle.query_vis_norm
        return route

    def _generate_from_prompt_logits(
        self,
        *,
        prompt_logits: torch.Tensor,
        past_key_values,
        attention_mask: torch.Tensor,
    ) -> str:
        tokenizer = self.inserted_model.processor.tokenizer
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        first_token_ids = torch.argmax(prompt_logits[:, -1, :], dim=-1, keepdim=True)
        if eos_token_id is not None and torch.all(first_token_ids == int(eos_token_id)):
            return ""

        remaining_new_tokens = max(int(self.inserted_model.max_tokens) - 1, 0)
        if remaining_new_tokens <= 0:
            decoded = self.inserted_model.processor.batch_decode(
                first_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return decoded[0] if decoded else ""

        extended_attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones(
                    attention_mask.shape[0],
                    1,
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                ),
            ],
            dim=1,
        )
        with torch.no_grad():
            generated_ids = self.inserted_model.model.generate(
                input_ids=first_token_ids,
                attention_mask=extended_attention_mask,
                past_key_values=past_key_values,
                pixel_values=None,
                **{
                    **self.inserted_model._generation_kwargs(),
                    "max_new_tokens": remaining_new_tokens,
                },
            )
        decoded = self.inserted_model.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return decoded[0] if decoded else ""

    def _build_slot(self, case: InsertCase) -> _MCKISlot:
        text_state, vis_state = self._extract_router_states_from_record(case)
        with torch.no_grad():
            router_key = self._encode_router_key(text_state, vis_state).detach()
        request = self.build_request(case, target_key="target_answer")
        image = request.get("image")
        reference_image = None
        if image is not None:
            reference_image = self.inserted_model._normalize_image_for_processor(image)
        return _MCKISlot(
            case_id=case.case_id,
            router_key=router_key,
            reference_question=case.question,
            reference_answer=case.target_answer,
            reference_image=reference_image,
        )

    def insert(self, case: InsertCase) -> None:
        self.active_slots.append(self._build_slot(case))

    def train_case(self, case: SingleInsertCase) -> LossResult:
        zero = self._zero()
        if self._router_optimizer is None:
            return LossResult(general=zero, locality=zero, total=zero, extras={"stage": "router_not_initialized"})

        slot_text_state, slot_vis_state = self._extract_router_states_from_record(case.insert_case)
        positive_records = [case.insert_case, *case.general_probes]
        negative_records = list(case.local_probes)
        negative_roles = [probe.role for probe in negative_records]
        positive_text, positive_vis = self._stack_router_states(positive_records)
        negative_text, negative_vis = self._stack_router_states(negative_records)

        self._router_optimizer.zero_grad(set_to_none=True)

        slot_key = self._encode_router_key(slot_text_state, slot_vis_state)

        positive_query_keys = self._encode_router_key(positive_text, positive_vis)
        positive_raw_scores = self._router_scores_from_keys(
            query_keys=positive_query_keys,
            slot_keys=slot_key,
        ).squeeze(-1)
        positive_logits = positive_raw_scores * float(self.mcki_config.router_logit_scale)
        positive_loss = -positive_logits.mean()
        positive_activate = (positive_raw_scores >= float(self.router_threshold)).to(torch.float32).mean()

        if negative_text.shape[0] == 0:
            negative_raw_scores = torch.empty((0,), device=self._model_device(), dtype=torch.float32)
            negative_loss = zero
            negative_reject = zero
        else:
            negative_query_keys = self._encode_router_key(negative_text, negative_vis)
            negative_raw_scores = self._router_scores_from_keys(
                query_keys=negative_query_keys,
                slot_keys=slot_key,
            ).squeeze(-1)
            negative_logits = negative_raw_scores * float(self.mcki_config.router_logit_scale)
            negative_log_weights = torch.tensor(
                [math.log(self._router_negative_weight_for_role(role)) for role in negative_roles],
                device=negative_logits.device,
                dtype=negative_logits.dtype,
            )
            weighted_negative_logits = negative_logits + negative_log_weights
            denom_terms = []
            for positive_logit in positive_logits:
                denom_terms.append(
                    torch.logsumexp(
                        torch.cat([positive_logit.view(1), weighted_negative_logits], dim=0),
                        dim=0,
                    )
                )
            negative_loss = torch.stack(denom_terms).mean() if denom_terms else zero
            negative_reject = (negative_raw_scores < float(self.router_threshold)).to(torch.float32).mean()

        total_loss = positive_loss + float(self.mcki_config.router_neg_weight) * negative_loss
        total_loss.backward()
        self._router_optimizer.step()

        return LossResult(
            general=positive_loss.detach(),
            locality=negative_loss.detach(),
            total=total_loss.detach(),
            extras={
                "stage": "router_train",
                "router_threshold": float(self.router_threshold),
                "positive_activate": positive_activate.detach(),
                "negative_reject": negative_reject.detach(),
            },
        )

    def _calibrate_router_threshold(self) -> None:
        if not self._router_calibration_cases:
            return
        positive_scores: list[float] = []
        negative_scores: list[float] = []
        for case in self._router_calibration_cases:
            slot = self._build_slot(case.insert_case)
            slot_key = slot.router_key

            positive_records = [case.insert_case, *case.general_probes]
            negative_records = list(case.local_probes)
            positive_text, positive_vis = self._stack_router_states(positive_records)
            negative_text, negative_vis = self._stack_router_states(negative_records)

            with torch.no_grad():
                positive_query_keys = self._encode_router_key(positive_text, positive_vis)
                positive_case_scores = self._router_scores_from_keys(
                    query_keys=positive_query_keys,
                    slot_keys=slot_key,
                ).squeeze(-1)
                positive_scores.extend(float(score) for score in positive_case_scores.cpu().tolist())

                if negative_text.shape[0] > 0:
                    negative_query_keys = self._encode_router_key(negative_text, negative_vis)
                    negative_case_scores = self._router_scores_from_keys(
                        query_keys=negative_query_keys,
                        slot_keys=slot_key,
                    ).squeeze(-1)
                    negative_scores.extend(float(score) for score in negative_case_scores.cpu().tolist())

        if not positive_scores and not negative_scores:
            return

        score_min, score_max = -1.0, 1.0
        values = sorted(
            {
                max(score_min, min(score_max, float(self.mcki_config.router_threshold_init))),
                *[max(score_min, min(score_max, float(score))) for score in positive_scores],
                *[max(score_min, min(score_max, float(score))) for score in negative_scores],
            }
        )
        candidates = [values[0] - 1e-6]
        for left, right in zip(values[:-1], values[1:]):
            candidates.append((left + right) / 2.0)
        candidates.append(values[-1])

        best_threshold = float(self.router_threshold)
        best_accuracy = -1.0
        for threshold in candidates:
            positive_correct = sum(1 for score in positive_scores if float(score) >= threshold)
            negative_correct = sum(1 for score in negative_scores if float(score) < threshold)
            total = len(positive_scores) + len(negative_scores)
            if total == 0:
                continue
            accuracy = (positive_correct + negative_correct) / total
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
        self.router_threshold = float(max(score_min, min(score_max, best_threshold)))

    def _run_negative_from_bundle(
        self,
        record,
        *,
        bundle: _MCKIRouteBundle,
        route: dict[str, Any],
        materialize_log_probs: bool,
        include_text: bool,
    ) -> RunResult:
        text = ""
        if include_text:
            text = self._generate_from_prompt_logits(
                prompt_logits=bundle.full_prompt_logits,
                past_key_values=bundle.full_past_key_values,
                attention_mask=bundle.attention_mask,
            )
        return self._finalize_run_result(
            record,
            logits=bundle.full_prompt_logits.to(torch.float32),
            labels=None,
            attention_mask=bundle.attention_mask.to(dtype=torch.float32, device=bundle.full_prompt_logits.device),
            text=text,
            materialize_log_probs=materialize_log_probs,
            data={
                "stage": "negative_answer_start",
                "activated": False,
                "matched_case_id": None,
                "route_score": route.get("route_score"),
                "raw_route_score": route.get("raw_route_score"),
                "router_threshold": float(self.router_threshold),
                "top1_case_id": route.get("top1_case_id"),
                "memory_size": route.get("memory_size"),
            },
        )

    def _run_positive_exact(
        self,
        record,
        *,
        request: dict[str, Any],
        slot: _MCKISlot,
        route: dict[str, Any],
        materialize_log_probs: bool,
        include_text: bool,
    ) -> RunResult:
        messages = self._build_positive_messages(
            prompt=request["prompt"],
            system_prompt=request.get("system_prompt"),
            image=request.get("image"),
            slot=slot,
        )
        inputs = self.inserted_model.mcki_prepare_generation_inputs_from_messages(
            messages,
            padding=False,
            add_generation_prompt=True,
        )
        with torch.no_grad():
            full_outputs = self.inserted_model.mcki_forward_cached(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=inputs.get("pixel_values"),
                pixel_values_videos=inputs.get("pixel_values_videos"),
                image_grid_thw=inputs.get("image_grid_thw"),
                video_grid_thw=inputs.get("video_grid_thw"),
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
                position_ids=inputs.get("position_ids"),
            )
        prompt_logits = full_outputs.logits[:, -1:, :].to(torch.float32)
        text = ""
        if include_text:
            text = self.inserted_model.mcki_generate_from_messages(messages, add_generation_prompt=True)
        return self._finalize_run_result(
            record,
            logits=prompt_logits,
            labels=None,
            attention_mask=inputs["attention_mask"].to(dtype=torch.float32, device=prompt_logits.device),
            text=text,
            materialize_log_probs=materialize_log_probs,
            data={
                "stage": "positive_exact_rerun",
                "activated": True,
                "matched_case_id": slot.case_id,
                "route_score": route.get("route_score"),
                "raw_route_score": route.get("raw_route_score"),
                "router_threshold": float(self.router_threshold),
                "top1_case_id": route.get("top1_case_id"),
                "memory_size": route.get("memory_size"),
            },
        )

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
        del grad_enabled
        if max_new_tokens is not None:
            with self._temporary_max_tokens(max_new_tokens):
                return self.run(
                    record,
                    target_key=target_key,
                    max_new_tokens=None,
                    include_text=include_text,
                    grad_enabled=False,
                    materialize_log_probs=materialize_log_probs,
                )

        if not self.active_slots:
            return super().run(
                record,
                target_key=target_key,
                max_new_tokens=None,
                include_text=include_text,
                grad_enabled=False,
                materialize_log_probs=materialize_log_probs,
            )

        request = self.build_request(record, target_key=target_key or "target_answer")
        bundle = self._build_route_bundle(
            prompt=request["prompt"],
            system_prompt=request.get("system_prompt"),
            image=request.get("image"),
        )
        route = self._route_from_query_key(bundle.query_router_key)
        slot = route.get("slot")
        if slot is None:
            return self._run_negative_from_bundle(
                record,
                bundle=bundle,
                route=route,
                materialize_log_probs=materialize_log_probs,
                include_text=include_text,
            )
        return self._run_positive_exact(
            record,
            request=request,
            slot=slot,
            route=route,
            materialize_log_probs=materialize_log_probs,
            include_text=include_text,
        )

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        request = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "image": image,
        }
        if not self.active_slots:
            return self.inserted_model.generate(prompt=prompt, system_prompt=system_prompt, image=image)

        bundle = self._build_route_bundle(prompt=prompt, system_prompt=system_prompt, image=image)
        route = self._route_from_query_key(bundle.query_router_key)
        slot = route.get("slot")
        if slot is None:
            return self._generate_from_prompt_logits(
                prompt_logits=bundle.full_prompt_logits,
                past_key_values=bundle.full_past_key_values,
                attention_mask=bundle.attention_mask,
            )
        messages = self._build_positive_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            image=image,
            slot=slot,
        )
        return self.inserted_model.mcki_generate_from_messages(messages, add_generation_prompt=True)

    def export_state(self) -> Dict[str, Any]:
        return {
            "router_threshold": float(self.router_threshold),
            "router_state": {
                "text_norm": self.router_text_norm.state_dict(),
                "vis_norm": self.router_vis_norm.state_dict(),
                "text_proj": self.router_text_proj.state_dict(),
                "vis_proj": self.router_vis_proj.state_dict(),
                "fuse_proj": self.router_fuse_proj.state_dict(),
            },
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        router_state = state.get("router_state")
        if router_state is None:
            raise ValueError("mcki checkpoint is missing router_state.")
        self.router_text_norm.load_state_dict(router_state["text_norm"], strict=True)
        self.router_vis_norm.load_state_dict(router_state["vis_norm"], strict=True)
        self.router_text_proj.load_state_dict(router_state["text_proj"], strict=True)
        self.router_vis_proj.load_state_dict(router_state["vis_proj"], strict=True)
        self.router_fuse_proj.load_state_dict(router_state["fuse_proj"], strict=True)
        if "router_threshold" not in state:
            raise ValueError("mcki checkpoint is missing router_threshold.")
        self.router_threshold = float(state["router_threshold"])
        self.clear_insertions()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | None,
        inserter_dir: str | Path,
        device: str = "auto",
    ) -> "MCKIInserter":
        inserter_path = Path(inserter_dir)
        with (inserter_path / "inserter_config.json").open("r", encoding="utf-8") as f:
            payload = json.load(f)
        saved_method_name = payload.get("method_name")
        accepted_method_names = {cls.method_name, "mcki"}
        if saved_method_name not in accepted_method_names:
            raise ValueError(
                f"mcki can only load checkpoints saved by method_name in {sorted(accepted_method_names)}, "
                f"got {saved_method_name!r}."
            )
        saved_config = payload.get("config") or {}
        parsed_config = MCKIConfig.from_dict(saved_config)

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
        inserter = cls(inserted_model=inserted_model, config=asdict(parsed_config))
        state = torch.load(
            inserter_path / payload.get("inserter_state_file", "inserter_state.pt"),
            map_location="cpu",
        )
        inserter.load_state(state)
        return inserter
