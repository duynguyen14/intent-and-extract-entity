# %% [markdown]
# # Semantic NLU candidate model - Colab training
#
# Upload `data_semantic.zip` generated from `D:\Project Real\RAG_RASA\data_semantic.zip`.
#
# This trains an LFM2.5 Encoder classifier that predicts the same labels used by
# the current Rasa-compatible `topCandidates` flow.

# %%
!nvidia-smi

# %%
!pip install -q -U "transformers>=4.44.0" "accelerate>=0.33.0" "safetensors>=0.4.4" scikit-learn pandas tqdm

# %% [markdown]
# ## 1. Upload and unzip data

# %%
from google.colab import files
uploaded = files.upload()

# %%
import os
import zipfile
from pathlib import Path

WORK_DIR = Path("/content/semantic_nlu")
DATA_DIR = WORK_DIR / "data_semantic"
MODEL_OUT = WORK_DIR / "semantic_nlu_model"

WORK_DIR.mkdir(parents=True, exist_ok=True)

zip_candidates = [name for name in uploaded.keys() if name.endswith(".zip")]
assert zip_candidates, "Please upload data_semantic.zip"

zip_path = Path(zip_candidates[0])
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(WORK_DIR)

if not DATA_DIR.exists() and (WORK_DIR / "data_semantic").exists():
    DATA_DIR = WORK_DIR / "data_semantic"

print("DATA_DIR:", DATA_DIR)
print(os.listdir(DATA_DIR))

# %% [markdown]
# ## 2. Load dataset

# %%
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, accuracy_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

train_rows = read_jsonl(DATA_DIR / "intent_train.jsonl")
eval_rows = read_jsonl(DATA_DIR / "intent_eval.jsonl")
api_catalog = json.loads((DATA_DIR / "api_catalog.json").read_text(encoding="utf-8"))
label_schema = json.loads((DATA_DIR / "label_schema.json").read_text(encoding="utf-8"))

labels = sorted({row["label"] for row in train_rows + eval_rows})
label2id = {label: idx for idx, label in enumerate(labels)}
id2label = {idx: label for label, idx in label2id.items()}

print("train:", len(train_rows), "eval:", len(eval_rows), "labels:", len(labels))
print(Counter(row["label"] for row in train_rows))
print(labels)

# %% [markdown]
# ## 3. Model config
#
# Use 350M if GPU has enough memory. If Colab is weak, switch to 230M.

# %%
MODEL_NAME = "LiquidAI/LFM2.5-Encoder-350M"
# MODEL_NAME = "LiquidAI/LFM2.5-Encoder-230M"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 12
LR_HEAD = 2e-3
LR_ENCODER = 2e-5
FREEZE_ENCODER = True
UNFREEZE_LAST_N_LAYERS = 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# %%
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
encoder = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

# %% [markdown]
# ## 4. Dataset and classifier

# %%
class IntentDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in enc.items()}
        item["labels"] = torch.tensor(label2id[row["label"]], dtype=torch.long)
        item["text"] = row["text"]
        return item


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class SemanticNluClassifier(nn.Module):
    def __init__(self, encoder, num_labels):
        super().__init__()
        self.encoder = encoder
        hidden_size = getattr(encoder.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(encoder.config, "dim", None)
        if hidden_size is None:
            raise ValueError("Cannot infer encoder hidden size.")
        self.dropout = nn.Dropout(0.15)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(pooled))
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits}


model = SemanticNluClassifier(encoder, len(labels)).to(device)

if FREEZE_ENCODER:
    for param in model.encoder.parameters():
        param.requires_grad = False

if UNFREEZE_LAST_N_LAYERS > 0:
    layers = None
    for attr in ("layers", "h", "block"):
        if hasattr(model.encoder, attr):
            layers = getattr(model.encoder, attr)
            break
    if layers is None and hasattr(model.encoder, "model"):
        for attr in ("layers", "h", "block"):
            if hasattr(model.encoder.model, attr):
                layers = getattr(model.encoder.model, attr)
                break
    if layers is not None:
        for layer in layers[-UNFREEZE_LAST_N_LAYERS:]:
            for param in layer.parameters():
                param.requires_grad = True

train_ds = IntentDataset(train_rows, tokenizer, MAX_LENGTH)
eval_ds = IntentDataset(eval_rows, tokenizer, MAX_LENGTH)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False)

head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
encoder_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
optimizer_groups = [{"params": head_params, "lr": LR_HEAD}]
if encoder_params:
    optimizer_groups.append({"params": encoder_params, "lr": LR_ENCODER})

optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=max(1, int(total_steps * 0.08)),
    num_training_steps=total_steps,
)

print("trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))

# %% [markdown]
# ## 5. Train and evaluate

# %%
def evaluate(model, loader):
    model.eval()
    all_labels = []
    all_preds = []
    all_top3_hits = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            labels_tensor = batch.pop("labels").to(device)
            batch.pop("text", None)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch, labels=labels_tensor)
            logits = out["logits"]
            total_loss += out["loss"].item()
            preds = logits.argmax(dim=-1)
            top3 = torch.topk(logits, k=min(3, logits.shape[-1]), dim=-1).indices
            all_labels.extend(labels_tensor.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_top3_hits.extend([
                int(label in topk.cpu().tolist())
                for label, topk in zip(labels_tensor, top3)
            ])

    acc = accuracy_score(all_labels, all_preds)
    top3_acc = float(np.mean(all_top3_hits)) if all_top3_hits else 0.0
    return {
        "loss": total_loss / max(1, len(loader)),
        "accuracy": acc,
        "top3Accuracy": top3_acc,
        "labels": all_labels,
        "preds": all_preds,
    }


best_top3 = -1.0
best_state = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    progress = tqdm(train_loader, desc=f"epoch {epoch}/{EPOCHS}")
    for batch in progress:
        labels_tensor = batch.pop("labels").to(device)
        batch.pop("text", None)
        batch = {k: v.to(device) for k, v in batch.items()}

        out = model(**batch, labels=labels_tensor)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        progress.set_postfix(loss=loss.item())

    metrics = evaluate(model, eval_loader)
    print(
        f"epoch={epoch}",
        f"train_loss={total_loss / max(1, len(train_loader)):.4f}",
        f"eval_loss={metrics['loss']:.4f}",
        f"acc={metrics['accuracy']:.4f}",
        f"top3={metrics['top3Accuracy']:.4f}",
    )

    if metrics["top3Accuracy"] > best_top3:
        best_top3 = metrics["top3Accuracy"]
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

if best_state is not None:
    model.load_state_dict(best_state)

metrics = evaluate(model, eval_loader)
print("FINAL:", {k: v for k, v in metrics.items() if k not in ("labels", "preds")})
print(classification_report(
    metrics["labels"],
    metrics["preds"],
    target_names=[id2label[i] for i in range(len(labels))],
    zero_division=0,
))

# %% [markdown]
# ## 6. Predict top candidates

# %%
intent_meta_by_label = {}
for item in api_catalog:
    intent_meta_by_label[item["label"]] = item

for row in train_rows + eval_rows:
    intent_meta_by_label.setdefault(
        row["label"],
        {
            "intent": row["intent"],
            "label": row["label"],
            "intentType": row["intentType"],
            "moduleCode": row["moduleCode"],
            "apiKey": row["apiKey"],
            "requiredEntities": [],
            "optionalEntities": [],
        },
    )


def predict_top_candidates(text, top_k=3):
    model.eval()
    enc = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc)["logits"]
        probs = torch.softmax(logits, dim=-1)[0]
        top = torch.topk(probs, k=min(top_k, len(labels)))

    candidates = []
    for rank, (label_id, score) in enumerate(zip(top.indices.cpu().tolist(), top.values.cpu().tolist()), start=1):
        label = id2label[label_id]
        meta = intent_meta_by_label.get(label, {})
        candidates.append(
            {
                "normalizerStatus": "success",
                "intent": meta.get("intent") or label.lower(),
                "confidence": round(float(score), 4),
                "moduleCode": meta.get("moduleCode") or "GENERAL",
                "intentType": meta.get("intentType") or label,
                "apiKey": meta.get("apiKey"),
                "arguments": {},
                "validation": {
                    "isValid": True,
                    "errors": [],
                },
                "debug": {
                    "rawEntities": {},
                    "mappedFields": [],
                },
                "error": None,
                "rank": rank,
            }
        )
    return candidates


test_texts = [
    "Thêm mới cho tôi hồ sơ",
    "Thêm mới cho tôi hồ sơ VOA",
    "thống kê hồ sơ VOA trong 4 ngày qua",
    "tra cứu evisa hộ chiếu E1234567",
    "VOA và EVISA khác nhau chỗ nào",
    "đây ảnh hộ chiếu đây",
    "thôi bỏ đi",
]

for text in test_texts:
    print("\nTEXT:", text)
    print(json.dumps(predict_top_candidates(text, top_k=3), ensure_ascii=False, indent=2))

# %% [markdown]
# ## 7. Export model

# %%
MODEL_OUT.mkdir(parents=True, exist_ok=True)

tokenizer.save_pretrained(MODEL_OUT / "encoder")
model.encoder.save_pretrained(MODEL_OUT / "encoder", safe_serialization=True)
torch.save(
    {
        "classifier_state_dict": model.classifier.state_dict(),
        "dropout": 0.15,
        "maxLength": MAX_LENGTH,
        "modelName": MODEL_NAME,
        "labels": labels,
        "label2id": label2id,
        "id2label": id2label,
    },
    MODEL_OUT / "classifier.pt",
)

(MODEL_OUT / "label_schema.json").write_text(
    json.dumps(label_schema, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
(MODEL_OUT / "api_catalog.json").write_text(
    json.dumps(api_catalog, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
(MODEL_OUT / "training_metrics.json").write_text(
    json.dumps(
        {
            "accuracy": metrics["accuracy"],
            "top3Accuracy": metrics["top3Accuracy"],
            "evalLoss": metrics["loss"],
            "modelName": MODEL_NAME,
            "freezeEncoder": FREEZE_ENCODER,
            "unfreezeLastNLayers": UNFREEZE_LAST_N_LAYERS,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Exported:", MODEL_OUT)
print(os.listdir(MODEL_OUT))

# %%
import shutil

zip_output = "/content/semantic_nlu_model.zip"
if os.path.exists(zip_output):
    os.remove(zip_output)
shutil.make_archive("/content/semantic_nlu_model", "zip", MODEL_OUT)
files.download(zip_output)

