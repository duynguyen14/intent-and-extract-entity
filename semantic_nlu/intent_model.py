from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .schemas import IntentCandidate
from .utils import read_json

logger = logging.getLogger(__name__)


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class SemanticNluClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, num_labels: int, dropout: float = 0.15):
        super().__init__()
        self.encoder = encoder
        hidden_size = getattr(encoder.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(encoder.config, "dim", None)
        if hidden_size is None:
            raise ValueError("Cannot infer encoder hidden size.")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(pooled))
        return {"logits": logits}


class IntentModel:
    def __init__(self, model_dir: Path, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        self.ready = False
        self.error: Optional[str] = None
        self.labels: List[str] = []
        self.label_to_meta: Dict[str, Dict[str, Any]] = {}
        self.max_length = 128
        self.tokenizer = None
        self.model: Optional[SemanticNluClassifier] = None

    def load(self) -> None:
        try:
            if not self.model_dir.exists():
                raise FileNotFoundError(f"Intent model dir not found: {self.model_dir}")

            encoder_dir = self.model_dir / "encoder"
            checkpoint_path = self.model_dir / "classifier.pt"
            catalog_path = self.model_dir / "api_catalog.json"

            if not encoder_dir.exists():
                raise FileNotFoundError(f"Intent encoder dir not found: {encoder_dir}")
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Intent classifier checkpoint not found: {checkpoint_path}")

            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            self.labels = list(checkpoint["labels"])
            self.max_length = int(checkpoint.get("maxLength", 128))

            self.tokenizer = AutoTokenizer.from_pretrained(
                encoder_dir,
                trust_remote_code=True,
            )
            encoder = AutoModel.from_pretrained(
                encoder_dir,
                trust_remote_code=True,
            )
            self.model = SemanticNluClassifier(
                encoder,
                len(self.labels),
                dropout=float(checkpoint.get("dropout", 0.15)),
            )
            self.model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
            self.model.to(self.device)
            self.model.eval()

            self.label_to_meta = {}
            if catalog_path.exists():
                for item in read_json(catalog_path):
                    self.label_to_meta[item["label"]] = item

            # Non-API/control labels are not always in api_catalog.
            label_schema_path = self.model_dir / "label_schema.json"
            if label_schema_path.exists():
                label_schema = read_json(label_schema_path)
                for label in label_schema.get("labels", []):
                    self.label_to_meta.setdefault(
                        label,
                        {
                            "label": label,
                            "intent": label.lower(),
                            "intentType": label,
                            "moduleCode": "GENERAL",
                            "apiKey": None,
                        },
                    )

            self.ready = True
            self.error = None
            logger.info("Intent model loaded from %s", self.model_dir)
        except Exception as exc:
            self.ready = False
            self.error = str(exc)
            logger.exception("Cannot load intent model: %s", exc)

    def predict(self, text: str, top_n: int) -> List[IntentCandidate]:
        if not self.ready or self.model is None or self.tokenizer is None:
            raise RuntimeError(self.error or "Intent model is not ready.")

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self.model(**enc)["logits"]
            probs = torch.softmax(logits, dim=-1)[0]
            top = torch.topk(probs, k=min(top_n, len(self.labels)))

        candidates: List[IntentCandidate] = []
        for rank, (label_id, score) in enumerate(
            zip(top.indices.cpu().tolist(), top.values.cpu().tolist()),
            start=1,
        ):
            label = self.labels[label_id]
            meta = self.label_to_meta.get(
                label,
                {
                    "intent": label.lower(),
                    "intentType": label,
                    "moduleCode": "GENERAL",
                    "apiKey": None,
                },
            )
            candidates.append(
                IntentCandidate(
                    label=label,
                    intent=meta.get("intent") or label.lower(),
                    confidence=round(float(score), 4),
                    moduleCode=meta.get("moduleCode") or "GENERAL",
                    intentType=meta.get("intentType") or label,
                    apiKey=meta.get("apiKey"),
                    rank=rank,
                )
            )
        return candidates
