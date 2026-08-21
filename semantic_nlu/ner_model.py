from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .utils import collect_raw_entities, read_json

logger = logging.getLogger(__name__)


class NerModel:
    def __init__(self, model_dir: Path, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        self.ready = False
        self.error: Optional[str] = None
        self.max_length = 160
        self.tokenizer = None
        self.model = None
        self.id2label: Dict[int, str] = {}

    def load(self) -> None:
        try:
            if not self.model_dir.exists():
                raise FileNotFoundError(f"NER model dir not found: {self.model_dir}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir,
                use_fast=True,
            )
            self.model = AutoModelForTokenClassification.from_pretrained(self.model_dir)
            self.model.to(self.device)
            self.model.eval()
            self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

            metrics_path = self.model_dir / "training_metrics.json"
            if metrics_path.exists():
                metrics = read_json(metrics_path)
                self.max_length = int(metrics.get("maxLength", self.max_length))

            self.ready = True
            self.error = None
            logger.info("NER model loaded from %s", self.model_dir)
        except Exception as exc:
            self.ready = False
            self.error = str(exc)
            logger.exception("Cannot load NER model: %s", exc)

    def extract(self, text: str) -> Dict[str, Any]:
        if not self.ready or self.model is None or self.tokenizer is None:
            raise RuntimeError(self.error or "NER model is not ready.")

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping").squeeze(0).tolist()
        model_inputs = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            output = self.model(**model_inputs)
            pred_ids = output.logits.argmax(dim=-1).squeeze(0).detach().cpu().tolist()

        entities = self._merge_bio(text, offsets, pred_ids)
        return {
            "entities": entities,
            "rawEntities": collect_raw_entities(entities),
        }

    def _merge_bio(
        self,
        text: str,
        offsets: List[Tuple[int, int]],
        tag_ids: List[int],
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None

        for (start, end), tag_id in zip(offsets, tag_ids):
            if start == end:
                continue

            tag = self.id2label.get(int(tag_id), "O")
            if tag == "O":
                if current:
                    results.append(current)
                    current = None
                continue

            if "-" not in tag:
                continue
            prefix, entity = tag.split("-", 1)

            if prefix == "B" or current is None or current["entity"] != entity:
                if current:
                    results.append(current)
                current = {
                    "entity": entity,
                    "start": int(start),
                    "end": int(end),
                }
            else:
                current["end"] = int(end)

        if current:
            results.append(current)

        normalized: List[Dict[str, Any]] = []
        for item in results:
            value = text[item["start"]:item["end"]].strip()
            if not value:
                continue
            normalized.append(
                {
                    "entity": item["entity"],
                    "start": item["start"],
                    "end": item["end"],
                    "value": value,
                    "raw": value,
                }
            )
        return normalized
