from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import torch
from tqdm.auto import tqdm

from knowledge_insertion.dataset.records import InsertCase, SingleInsertCase
from knowledge_insertion.inserters.base import BaseInserter, LossResult, RunResult
from knowledge_insertion.model_loader.text_encoder import TextEncoder, TextEncoderConfig


@dataclass
class IKEConfig:
    top_k: int = 8
    text_encoder: dict | None = None

    @classmethod
    def from_dict(cls, data: Dict | None) -> "IKEConfig":
        return cls(**dict(data or {}))


class IKEInserter(BaseInserter):
    method_name = "ike"

    def __init__(self, inserted_model, config: Dict | None = None):
        super().__init__(inserted_model=inserted_model, config=config)
        self.ike_config = IKEConfig.from_dict(config)
        self.text_encoder_config = TextEncoderConfig.from_dict(self.ike_config.text_encoder)
        self.config = {
            **asdict(self.ike_config),
            "text_encoder": asdict(self.text_encoder_config),
        }
        encoder_device = str(self.inserted_model.model.device)
        self.text_encoder = TextEncoder(self.text_encoder_config, device=encoder_device, trainable=False)
        self.base_examples: List[str] = []
        self.base_embeddings: torch.Tensor | None = None
        self.active_examples: List[str] = []

    def requires_grad_during_training_runs(self) -> bool:
        return False

    def training_epochs(self) -> int:
        return 0

    def begin_training(
        self,
        train_cases: Sequence[SingleInsertCase],
        val_cases: Sequence[SingleInsertCase] | None = None,
    ) -> None:
        del val_cases
        self.base_examples = []
        self.base_embeddings = None
        self.clear_insertions()
        progress = tqdm(
            train_cases,
            desc="Building IKE cache",
            dynamic_ncols=True,
            leave=True,
        )
        try:
            for case in progress:
                progress.set_postfix(case=case.insert_case.case_id)
                examples = [
                    self._insert_case_example(case.insert_case),
                    *self._probe_examples(case.insert_case, case.general_probes, case.local_probes),
                ]
                self.base_embeddings = self._append_examples(self.base_examples, self.base_embeddings, examples)
        finally:
            progress.close()

    def _normalize_example_text(self, text: str | None) -> str:
        return " ".join((text or "").split())

    def _new_fact_text(self, case: InsertCase) -> str:
        prompt = self._normalize_example_text(case.question)
        answer = self._normalize_example_text(case.target_answer)
        return f"{prompt} {answer}".strip()

    def _icl_example(self, *, new_fact: str, prompt: str, answer: str | None = None) -> str:
        prompt_text = self._normalize_example_text(prompt)
        answer_text = self._normalize_example_text(answer)
        prompt_line = f"{prompt_text} {answer_text}".strip() if answer_text else prompt_text
        return f"New Fact: {new_fact}\nPrompt: {prompt_line}\n\n"

    def _insert_case_example(self, case: InsertCase) -> str:
        new_fact = self._new_fact_text(case)
        return self._icl_example(new_fact=new_fact, prompt=new_fact)

    def _probe_examples(self, case: InsertCase, general_probes, local_probes) -> List[str]:
        examples = []
        new_fact = self._new_fact_text(case)
        for probe in [*general_probes, *local_probes]:
            if probe.expected_answer is None:
                continue
            examples.append(
                self._icl_example(
                    new_fact=new_fact,
                    prompt=probe.question,
                    answer=probe.expected_answer,
                )
            )
        return examples

    def _query_example(self, case: InsertCase) -> str:
        new_fact = self._new_fact_text(case)
        return self._icl_example(new_fact=new_fact, prompt=new_fact)

    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        if not texts:
            hidden_size = getattr(self.text_encoder.model.config, "hidden_size")
            return torch.empty((0, hidden_size), device=self.text_encoder.device)
        with torch.no_grad():
            return self.text_encoder(texts).detach()

    def _append_examples(self, storage: List[str], embeddings: torch.Tensor | None, examples: List[str]):
        if not examples:
            return embeddings

        new_embeddings = self._encode_texts(examples)
        storage.extend(examples)
        if embeddings is None:
            return new_embeddings
        return torch.cat([embeddings, new_embeddings], dim=0)

    def insert(self, case: InsertCase) -> None:
        retrieved = self._retrieve(case)
        current_example = self._insert_case_example(case)
        for example in [*retrieved, current_example]:
            if example not in self.active_examples:
                self.active_examples.append(example)

    def clear_insertions(self) -> None:
        self.active_examples = []

    def _retrieve(self, case: InsertCase) -> List[str]:
        if not self.base_examples or self.base_embeddings is None:
            return []

        if self.ike_config.top_k <= 0:
            return []

        query_embedding = self._encode_texts([self._query_example(case)])
        scores = torch.matmul(query_embedding, self.base_embeddings.T).squeeze(0)
        k = min(self.ike_config.top_k, len(self.base_examples))
        top_indices = torch.topk(scores, k=k).indices.tolist()
        return [self.base_examples[index] for index in top_indices]

    def _build_augmented_prompt(self, prompt: str) -> str:
        if not self.active_examples:
            return prompt

        prefix = "".join(self.active_examples)
        prompt_text = self._normalize_example_text(prompt)
        return f"{prefix}Prompt: {prompt_text}"

    def _augmented_record(self, record, *, target_key: str | None):
        effective_target_key = "target_answer" if target_key is None else target_key
        request = self.build_request(record, target_key=effective_target_key)
        augmented = {
            "prompt": self._build_augmented_prompt(request["prompt"]),
            "image": request.get("image"),
            "case_id": request.get("case_id"),
            "probe_id": request.get("case_id"),
            "role": self._record_role(record),
            "language": request.get("language"),
        }
        if request.get("target_text") is not None:
            augmented[effective_target_key] = request["target_text"]
        return augmented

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
        if not self.active_examples:
            return super().run(
                record,
                target_key=target_key,
                max_new_tokens=max_new_tokens,
                include_text=include_text,
                grad_enabled=grad_enabled,
                materialize_log_probs=materialize_log_probs,
            )
        augmented_record = self._augmented_record(record, target_key=target_key)
        result = super().run(
            augmented_record,
            target_key=target_key,
            max_new_tokens=max_new_tokens,
            include_text=False,
            grad_enabled=grad_enabled,
            materialize_log_probs=materialize_log_probs,
        )
        if not include_text:
            return result

        prompt = self.prepare_prompt(augmented_record)
        with self._temporary_max_tokens(max_new_tokens):
            result.text = self.inserted_model.generate(
                prompt=prompt["prompt"],
                system_prompt=prompt["system_prompt"],
                image=prompt["image"],
            )
        return result

    def generate(self, prompt: str, system_prompt: str | None = None, image: str | None = None) -> str:
        if not self.active_examples:
            return self.inserted_model.generate(prompt=prompt, system_prompt=system_prompt, image=image)

        return self.inserted_model.generate(
            prompt=self._build_augmented_prompt(prompt),
            system_prompt=system_prompt,
            image=image,
        )

    def loss(
        self,
        *,
        general_runs,
        local_runs,
        local_baselines,
    ) -> LossResult:
        del general_runs, local_runs, local_baselines
        zero = self._zero()
        return LossResult(general=zero, locality=zero, total=zero)

    def export_state(self) -> Dict:
        return {
            "ike_config": asdict(self.ike_config),
            "base_examples": list(self.base_examples),
            "base_embeddings": None if self.base_embeddings is None else self.base_embeddings.detach().cpu(),
        }

    def load_state(self, state: Dict) -> None:
        self.ike_config = IKEConfig.from_dict(state.get("ike_config") or self.config)
        self.text_encoder_config = TextEncoderConfig.from_dict(self.ike_config.text_encoder)
        self.config = {
            **asdict(self.ike_config),
            "text_encoder": asdict(self.text_encoder_config),
        }
        encoder_device = str(self.inserted_model.model.device)
        self.text_encoder = TextEncoder(self.text_encoder_config, device=encoder_device, trainable=False)
        self.base_examples = list(state.get("base_examples") or [])
        embeddings = state.get("base_embeddings")
        self.base_embeddings = None if embeddings is None else embeddings.to(self.text_encoder.device)
        self.active_examples = []
