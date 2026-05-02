import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import torch
from torch.nn import functional as F
try:
    from torch.func import functional_call
except Exception:  # noqa: BLE001
    from torch.nn.utils.stateless import functional_call

from knowledge_insertion.cli.logging_utils import print_console_and_log

from .local_model import LocalModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_IMAGE_ROOT = PROJECT_ROOT / "data" / "CrossCult-KIBench" / "images"
LANGUAGE_SYSTEM_PROMPTS = {
    "en": "Please answer briefly in one sentence.",
    "zh": "请用一句话简单回答。",
    "ar": "يرجى الإجابة بإيجاز في جملة واحدة.",
}


def _first_non_empty(record: Any, names: Sequence[str]) -> Any:
    for name in names:
        if isinstance(record, dict):
            value = record.get(name)
        else:
            value = getattr(record, name, None)
        if value is not None and value != "":
            return value
    return None


def resolve_benchmark_image_path(image: str | None) -> str | None:
    if not image:
        return image

    image_path = Path(image)
    if image_path.is_absolute() or image_path.exists():
        return str(image_path)

    candidate = BENCHMARK_IMAGE_ROOT / image_path
    if candidate.exists():
        return str(candidate)

    return image


def benchmark_system_prompt(language: str | None) -> str | None:
    if not language:
        return None

    normalized = str(language).strip().lower().replace("_", "-")
    if normalized in LANGUAGE_SYSTEM_PROMPTS:
        return LANGUAGE_SYSTEM_PROMPTS[normalized]

    prefix = normalized.split("-", 1)[0]
    return LANGUAGE_SYSTEM_PROMPTS.get(prefix)


class InsertedModel(LocalModel):
    def __init__(self, model_path: str, max_tokens: int = 100, device: str = "auto"):
        super().__init__(model_path=model_path, max_tokens=max_tokens, device=device)
        self.model_path_or_name = model_path
        self._reported_parameter_selection_keys: set[tuple[str, tuple[str, ...]]] = set()

    def build_messages(
        self,
        prompt: str,
        system_prompt: str | None = None,
        image: str | None = None,
        assistant_text: str | None = None,
    ) -> List[Dict[str, Any]]:
        messages = super()._build_messages(prompt=prompt, system_prompt=system_prompt, image=image)
        if assistant_text:
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_text}],
                }
            )
        return messages

    def record_to_request(self, record: Any, target_key: str = "target_answer") -> Dict[str, Any]:
        prompt = _first_non_empty(record, ("question", "insert_prompt", "prompt"))
        if not prompt:
            raise ValueError("Missing question/insert_prompt/prompt in record.")

        return {
            "prompt": prompt,
            "system_prompt": benchmark_system_prompt(_first_non_empty(record, ("language",))),
            "image": resolve_benchmark_image_path(_first_non_empty(record, ("image",))),
            "target_text": _first_non_empty(record, (target_key, "expected_answer", "answer")),
            "case_id": _first_non_empty(record, ("case_id", "probe_id", "id")),
            "topic": _first_non_empty(record, ("topic",)),
            "scenario_name": _first_non_empty(record, ("scenario_name",)),
            "language": _first_non_empty(record, ("language",)),
        }

    def _request_payload_text(self, request: Dict[str, Any], include_target: bool) -> str:
        payload = {
            key: value
            for key, value in request.items()
            if key not in {"image", "target_text", "target_answer", "expected_answer", "answer"}
            and value not in (None, "", [], {})
        }
        if include_target and request.get("target_text") is not None:
            payload["target_text"] = request["target_text"]
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def request_to_text_view(
        self,
        record_or_request: Any,
        target_key: str = "target_answer",
        include_target: bool = False,
        add_generation_prompt: bool | None = None,
    ) -> str:
        if isinstance(record_or_request, dict) and "prompt" in record_or_request:
            request = dict(record_or_request)
        else:
            request = self.record_to_request(record_or_request, target_key=target_key)

        assistant_text = request.get("target_text") if include_target else None
        if add_generation_prompt is None:
            add_generation_prompt = assistant_text is None
        messages = self.build_messages(
            prompt=self._request_payload_text(request, include_target=False),
            system_prompt=request.get("system_prompt"),
            image=request.get("image"),
            assistant_text=assistant_text,
        )
        rendered = self._apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        if isinstance(rendered, str):
            return rendered
        if isinstance(rendered, list):
            return "\n".join(str(item) for item in rendered)
        return str(rendered)

    def prepare_generation_inputs(
        self,
        prompts: Sequence[str],
        system_prompts: Sequence[str | None] | None = None,
        images: Sequence[str | None] | None = None,
        add_generation_prompt: bool = True,
        padding: bool = True,
    ):
        if system_prompts is None:
            system_prompts = [None] * len(prompts)
        if images is None:
            images = [None] * len(prompts)

        batched_messages = [
            self.build_messages(prompt=prompt, system_prompt=system_prompt, image=image)
            for prompt, system_prompt, image in zip(prompts, system_prompts, images)
        ]
        if not add_generation_prompt:
            raise ValueError("prepare_generation_inputs currently expects add_generation_prompt=True.")
        inputs = self._prepare_generation_inputs(batched_messages, padding=padding)
        return self._move_inputs_to_model_device(inputs)

    def mcki_prepare_generation_inputs_from_messages(
        self,
        messages,
        *,
        padding: bool = False,
        add_generation_prompt: bool = True,
    ):
        prompt = self._apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        batch_images = self._batch_images_from_messages(messages)
        images_exist = any(image is not None for image_list in batch_images for image in image_list)
        processor_kwargs = {
            "text": prompt,
            "images": batch_images if images_exist else None,
            "return_tensors": "pt",
            "padding": padding,
        }
        tokenizer = getattr(self.processor, "tokenizer", None)
        bos_token = getattr(tokenizer, "bos_token", None)
        single_prompt = prompt[0] if isinstance(prompt, list) else prompt
        if bos_token is not None and isinstance(single_prompt, str) and single_prompt.startswith(bos_token):
            processor_kwargs["add_special_tokens"] = False
        inputs = self.processor(**processor_kwargs)
        return self._move_inputs_to_model_device(inputs)

    def mcki_generate_from_messages(self, messages, *, add_generation_prompt: bool = True) -> str:
        inputs = self.mcki_prepare_generation_inputs_from_messages(
            messages,
            padding=False,
            add_generation_prompt=add_generation_prompt,
        )
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                **self._generation_kwargs(),
            )
        output_text = self._decode_generated_ids(inputs, generated_ids)
        return output_text[0] if output_text else ""

    def build_prompt_batch(self, records: Sequence[Any]):
        requests = [self.record_to_request(record) for record in records]
        return self.prepare_generation_inputs(
            prompts=[item["prompt"] for item in requests],
            system_prompts=[item.get("system_prompt") for item in requests],
            images=[item["image"] for item in requests],
            add_generation_prompt=True,
            padding=True,
        )

    def build_supervised_batch(
        self,
        records: Sequence[Any],
        target_key: str = "target_answer",
        *,
        return_prompt_lengths: bool = False,
    ):
        requests = [self.record_to_request(record, target_key=target_key) for record in records]
        prompts = [item["prompt"] for item in requests]
        images = [item["image"] for item in requests]
        targets = [item["target_text"] for item in requests]

        if any(target is None for target in targets):
            raise ValueError("Missing target text for supervised batch.")

        prompt_messages = [
            self.build_messages(
                prompt=prompt,
                system_prompt=request.get("system_prompt"),
                image=image,
            )
            for request, prompt, image in zip(requests, prompts, images)
        ]
        full_messages = [
            self.build_messages(
                prompt=prompt,
                system_prompt=request.get("system_prompt"),
                image=image,
                assistant_text=target,
            )
            for request, prompt, image, target in zip(requests, prompts, images, targets)
        ]

        prompt_inputs = self._apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        full_inputs = self._apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )

        prompt_inputs = self._move_inputs_to_model_device(prompt_inputs)
        full_inputs = self._move_inputs_to_model_device(full_inputs)

        labels = full_inputs["input_ids"].clone()
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100


        prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1).tolist()
        for index, prompt_length in enumerate(prompt_lengths):
            labels[index, : int(prompt_length)] = -100

        if return_prompt_lengths:
            return full_inputs, labels, prompt_lengths
        return full_inputs, labels

    def _forward_with_deltas(self, inputs, *, labels=None, parameter_deltas: Dict[str, torch.Tensor] | None = None):
        loss_inputs = self._answer_only_loss_inputs(labels)
        model_inputs = dict(inputs)
        model_labels = labels
        if loss_inputs is not None:
            model_inputs["logits_to_keep"] = loss_inputs["logits_to_keep"]
            model_labels = None
        if torch.is_grad_enabled():
            model_inputs["use_cache"] = False

        if not parameter_deltas:
            outputs = self.model(**model_inputs, labels=model_labels)
        else:
            named_parameters = dict(self.model.named_parameters())
            overridden_parameters = {}
            for name, parameter in named_parameters.items():
                delta = parameter_deltas.get(name)
                if delta is None:
                    overridden_parameters[name] = parameter
                else:
                    overridden_parameters[name] = parameter + delta.to(device=parameter.device, dtype=parameter.dtype)
            outputs = functional_call(self.model, overridden_parameters, (), {**model_inputs, "labels": model_labels})

        if loss_inputs is not None:
            vocab_size = getattr(getattr(self.model.config, "text_config", None), "vocab_size", None)
            if vocab_size is None:
                vocab_size = self.model.config.vocab_size
            outputs.loss = self.model.loss_function(
                logits=outputs.logits,
                labels=labels,
                vocab_size=vocab_size,
                shift_labels=loss_inputs["shift_labels"],
            )
        return outputs

    def _answer_only_loss_inputs(self, labels: torch.Tensor | None) -> Dict[str, torch.Tensor | int] | None:
        if labels is None:
            return None

        target_mask = labels != -100
        if not target_mask.any():
            return None


        first_target_positions = target_mask.to(dtype=torch.int64).argmax(dim=1)
        start_index = max(int(first_target_positions.min().item()) - 1, 0)
        logits_to_keep = int(labels.shape[1] - start_index)
        shift_labels = F.pad(labels[:, start_index + 1 :], (0, 1), value=-100).contiguous()
        return {
            "logits_to_keep": logits_to_keep,
            "shift_labels": shift_labels,
        }

    def compute_insert_loss(
        self,
        records: Sequence[Any],
        target_key: str = "target_answer",
        parameter_deltas: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        inputs, labels = self.build_supervised_batch(records, target_key=target_key)
        outputs = self._forward_with_deltas(inputs, labels=labels, parameter_deltas=parameter_deltas)
        return outputs.loss

    def _last_hidden_extraction_plan(self) -> dict[str, str]:
        model_type = getattr(self.model.config, "model_type", None)
        if model_type in {"internvl", "qwen3_5"}:
            language_model = getattr(getattr(self.model, "model", None), "language_model", None)
            layers = getattr(language_model, "layers", None)
            if layers is None or len(layers) == 0:
                raise RuntimeError(f"Unable to locate language_model.layers for model_type={model_type}.")
            module_name = f"model.language_model.layers.{len(layers) - 1}"
            return {"mode": "hook", "module_name": module_name}
        raise RuntimeError(
            f"Unsupported last-hidden extraction path for model_type={model_type!r}. Add an explicit model branch."
        )

    def mcki_prepare_inputs(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values=None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        is_first_iteration: bool | None = None,
    ):
        if is_first_iteration is None:
            is_first_iteration = past_key_values is None
        return self.model.prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
            use_cache=True,
            is_first_iteration=is_first_iteration,
        )

    def mcki_forward_cached(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values=None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        is_first_iteration: bool | None = None,
    ):
        model_inputs = self.mcki_prepare_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
            is_first_iteration=is_first_iteration,
        )
        if model_inputs.get("logits_to_keep", None) is None:
            model_inputs.pop("logits_to_keep", None)
        return self.model(
            **model_inputs,
            return_dict=True,
            output_hidden_states=output_hidden_states,
        )

    def _last_hidden_from_output(self, output):
        if torch.is_tensor(output):
            return output
        if isinstance(output, (tuple, list)):
            for value in output:
                if torch.is_tensor(value):
                    return value
        return None

    def language_hidden_size(self) -> int:
        for config_name in ("text_config", "llm_config"):
            config = getattr(self.model.config, config_name, None)
            hidden_size = getattr(config, "hidden_size", None)
            if hidden_size is not None:
                return int(hidden_size)
        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
        first_parameter = next(self.model.parameters(), None)
        if first_parameter is None:
            raise RuntimeError("Unable to infer language hidden size from model.")
        return int(first_parameter.shape[-1])

    def multimodal_token_masks(
        self,
        input_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if input_ids is None or attention_mask is None:
            return None, None

        image_token_id = getattr(self.model.config, "image_token_id", None)
        if image_token_id is None:
            for config_name in ("text_config", "llm_config"):
                config = getattr(self.model.config, config_name, None)
                image_token_id = getattr(config, "image_token_id", None)
                if image_token_id is not None:
                    break

        visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        if image_token_id is not None:
            visual_mask = input_ids == int(image_token_id)
        visual_mask = visual_mask & attention_mask.bool()
        text_mask = attention_mask.bool() & ~visual_mask
        return visual_mask, text_mask

    def _select_parameter_matches(
        self,
        patterns: Iterable[str],
    ) -> tuple[Dict[str, torch.nn.Parameter], list[tuple[str, list[str]]], list[str]]:
        pattern_list = list(patterns)
        compiled = [(pattern, re.compile(pattern)) for pattern in pattern_list]
        named_parameters = list(self.model.named_parameters())
        all_names = [name for name, _ in named_parameters]
        selected: Dict[str, torch.nn.Parameter] = {}
        per_pattern_hits: list[tuple[str, list[str]]] = []
        for pattern_text, pattern in compiled:
            hits: list[str] = []
            for name, parameter in named_parameters:
                if pattern.search(name):
                    selected[name] = parameter
                    hits.append(name)
            per_pattern_hits.append((pattern_text, hits))
        return selected, per_pattern_hits, all_names

    def _matched_layer_names(self, parameter_names: Iterable[str]) -> list[str]:
        layers: list[str] = []
        seen = set()
        for name in parameter_names:
            match = re.search(r"(.+?layers\.\d+)", name)
            layer_name = match.group(1) if match else name.rsplit(".", 1)[0]
            if layer_name in seen:
                continue
            seen.add(layer_name)
            layers.append(layer_name)
        return layers

    def _log_parameter_selection_report(
        self,
        *,
        selection_name: str,
        patterns: Sequence[str],
        per_pattern_hits: Sequence[tuple[str, Sequence[str]]],
        all_names: Sequence[str],
    ) -> None:
        key = (selection_name, tuple(patterns))
        if key in self._reported_parameter_selection_keys:
            return
        self._reported_parameter_selection_keys.add(key)

        print_console_and_log(
            f"[param-match] selection={selection_name} model={self.model_path_or_name} pattern_count={len(patterns)}",
            flush=True,
        )
        for pattern_text, hits in per_pattern_hits:
            layers = self._matched_layer_names(hits)
            if layers:
                layer_text = ", ".join(layers)
            else:
                sample_text = ", ".join(all_names[:8]) if all_names else "<no parameters>"
                layer_text = f"<NO MATCH> sample_parameters={sample_text}"
            print_console_and_log(
                f"[param-match] selection={selection_name} pattern={pattern_text} match_count={len(hits)} layers={layer_text}",
                flush=True,
            )

    def select_parameters_with_report(
        self,
        patterns: Iterable[str],
        *,
        selection_name: str,
    ) -> Dict[str, torch.nn.Parameter]:
        pattern_list = list(patterns)
        selected, per_pattern_hits, all_names = self._select_parameter_matches(pattern_list)
        self._log_parameter_selection_report(
            selection_name=selection_name,
            patterns=pattern_list,
            per_pattern_hits=per_pattern_hits,
            all_names=all_names,
        )
        return selected

    @contextmanager
    def apply_parameter_deltas(self, deltas: Dict[str, torch.Tensor]):
        params = dict(self.model.named_parameters())
        originals: Dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, delta in deltas.items():
                    if name not in params:
                        continue
                    parameter = params[name]
                    originals[name] = parameter.detach().to(device="cpu", copy=True)
                    parameter.add_(delta.to(device=parameter.device, dtype=parameter.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, original in originals.items():
                    if name not in params:
                        continue
                    params[name].copy_(original.to(device=params[name].device, dtype=params[name].dtype))
