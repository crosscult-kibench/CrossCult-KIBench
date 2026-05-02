from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
try:
    from sentence_transformers import SentenceTransformer
except Exception:  # noqa: BLE001
    SentenceTransformer = None


@dataclass
class TextEncoderConfig:
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    max_length: int = 512
    normalize: bool = True

    @classmethod
    def from_dict(cls, data: dict | None) -> "TextEncoderConfig":
        return cls(**dict(data or {}))


class TextEncoder(nn.Module):
    def __init__(
        self,
        config: TextEncoderConfig,
        *,
        device: str = "cpu",
        trainable: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = device
        self.backend = (
            "sentence_transformer"
            if SentenceTransformer is not None and "sentence-transformers" in self.config.model_name
            else "auto_model"
        )
        if self.backend == "sentence_transformer":
            self.tokenizer = None
            self.model = SentenceTransformer(self.config.model_name, device=self.device)
            self.model.to(self.device)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self.model = AutoModel.from_pretrained(self.config.model_name)
            self.model.to(self.device)

        if not trainable:
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad = False

    def export_config(self) -> dict:
        return asdict(self.config)

    def _pool(self, outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_state = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        pooled = (hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        if self.config.normalize:
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return pooled

    def _sentence_transformer_forward(self, texts: Sequence[str]) -> torch.Tensor:
        features = self.model.tokenize(list(texts))
        features = {key: value.to(self.device) for key, value in features.items()}
        outputs = self.model(features)
        pooled = outputs["sentence_embedding"]
        if self.config.normalize:
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return pooled

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            if self.backend == "sentence_transformer":
                hidden_size = self.model.get_sentence_embedding_dimension()
            else:
                hidden_size = getattr(self.model.config, "hidden_size", None)
            if hidden_size is None:
                raise ValueError("TextEncoder requires non-empty texts.")
            return torch.empty((0, hidden_size), device=self.device)

        if self.backend == "sentence_transformer":
            return self._sentence_transformer_forward(texts)

        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        outputs = self.model(**encoded)
        return self._pool(outputs, encoded["attention_mask"])
