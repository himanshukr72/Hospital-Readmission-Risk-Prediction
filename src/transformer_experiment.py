"""Leakage-aware FT-Transformer experiment for the UCI diabetes readmission dataset.

Run from the repository root:
    python -m pip install -r requirements-transformer.txt
    python -m src.transformer_experiment --data data/raw/diabetic_data.csv

This experiment is intentionally separate from the existing training pipelines.
It uses patient-disjoint train/calibration/threshold/test partitions and fits all
feature preprocessing on training patients only.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .features import EXCLUDE, NUM, features


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def grouped_split(y: pd.Series, groups: pd.Series, folds: int, seed: int):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return next(splitter.split(np.zeros(len(y)), y, groups))


class FeatureTokenizer:
    """Train-only numeric scaling and categorical vocabularies."""
    def fit(self, frame: pd.DataFrame):
        self.columns = list(frame.columns)
        self.numeric = [c for c in self.columns if c in NUM]
        self.categorical = [c for c in self.columns if c not in self.numeric]
        self.medians = {}
        self.means = {}
        self.stds = {}
        for col in self.numeric:
            values = pd.to_numeric(frame[col], errors="coerce")
            med = float(values.median()) if values.notna().any() else 0.0
            filled = values.fillna(med).to_numpy(dtype=np.float32)
            self.medians[col] = med
            self.means[col] = float(filled.mean())
            sd = float(filled.std())
            self.stds[col] = sd if sd > 1e-6 else 1.0
        self.vocab = {}
        for col in self.categorical:
            values = frame[col].fillna("__MISSING__").astype(str)
            categories = sorted(values.unique().tolist())
            self.vocab[col] = {v: i + 1 for i, v in enumerate(categories)}
        self.cardinalities = [len(self.vocab[c]) + 1 for c in self.categorical]
        return self

    def transform(self, frame: pd.DataFrame):
        n = len(frame)
        if self.numeric:
            num = np.column_stack([
                (pd.to_numeric(frame[c], errors="coerce").fillna(self.medians[c]).to_numpy(dtype=np.float32)
                 - self.means[c]) / self.stds[c]
                for c in self.numeric
            ]).astype(np.float32)
        else:
            num = np.zeros((n, 0), dtype=np.float32)
        if self.categorical:
            cat_cols = []
            for c in self.categorical:
                mapping = self.vocab[c]
                cat_cols.append(frame[c].fillna("__MISSING__").astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
            cat = np.column_stack(cat_cols).astype(np.int64)
        else:
            cat = np.zeros((n, 0), dtype=np.int64)
        return num, cat


class FTTransformer(nn.Module):
    """Compact feature-tokenized Transformer for mixed tabular features."""
    def __init__(self, n_numeric: int, cardinalities: list[int], d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.n_numeric = n_numeric
        self.n_categorical = len(cardinalities)
        self.num_weight = nn.Parameter(torch.randn(n_numeric, d_model) * 0.02)
        self.num_bias = nn.Parameter(torch.zeros(n_numeric, d_model))
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, d_model) for cardinality in cardinalities
        ])
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model // 2, 1))

    def forward(self, numeric, categorical):
        tokens = []
        if self.n_numeric:
            tokens.append(numeric.unsqueeze(-1) * self.num_weight.unsqueeze(0)
                          + self.num_bias.unsqueeze(0))
        if self.n_categorical:
            tokens.append(torch.stack([
                emb(categorical[:, i]) for i, emb in enumerate(self.cat_embeddings)
            ], dim=1))
        x = torch.cat(tokens, dim=1)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = self.encoder(torch.cat([cls, x], dim=1))
        return self.head(self.norm(x[:, 0])).squeeze(-1)


def predict_logits(model, loader, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for num, cat, _ in loader:
            outputs.append(model(num.to(device), cat.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def make_loader(num, cat, y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(num), torch.from_numpy(cat),
                       torch.from_numpy(np.asarray(y, dtype=np.float32)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def fit_model(model, train_loader, val_loader, device, epochs, lr, patience, pos_weight):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    best_ap, best_state, best_epoch, stale = -1.0, None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for num, cat, target in train_loader:
            num, cat, target = num.to(device), cat.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(num, cat), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        logits = predict_logits(model, val_loader, device)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        labels = np.concatenate([batch[2].numpy() for batch in val_loader])
        ap = average_precision_score(labels, probs)
        history.append({"epoch": epoch, "validation_average_precision": float(ap)})
        if ap > best_ap + 1e-5:
            best_ap, best_epoch, stale = float(ap), epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return model, history, best_epoch, best_ap


def sigmoid_calibrate(cal_logits, y_cal, logits):
    # Logistic regression on logits is Platt/sigmoid calibration.
    calibrator = LogisticRegression(C=1e6, solver="lbfgs")
    calibrator.fit(np.asarray(cal_logits).reshape(-1, 1), np.asarray(y_cal))
    return calibrator, calibrator.predict_proba(np.asarray(logits).reshape(-1, 1))[:, 1]


def choose_f1_threshold(y, probabilities):
    candidates = np.unique(np.r_[np.linspace(0.01, 0.99, 199), probabilities])
    values = [f1_score(y, probabilities >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(values))])


def metric_row(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc_average_precision": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/diabetic_data.csv")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true",
                        help="Use 3,000 sampled patients for a smoke experiment.")
    args = parser.parse_args()
    seed_everything(args.seed)

    raw = pd.read_csv(args.data, dtype=str, keep_default_na=False).drop_duplicates()
    raw = raw[~raw.discharge_disposition_id.isin(EXCLUDE)].copy()
    if args.quick:
        ids = raw.patient_nbr.drop_duplicates().sample(
            min(3000, raw.patient_nbr.nunique()), random_state=args.seed)
        raw = raw[raw.patient_nbr.isin(ids)]
    raw = raw.reset_index(drop=True)
    y = raw.readmitted.eq("<30").astype(int).reset_index(drop=True)
    groups = raw.patient_nbr.reset_index(drop=True)
    x = features(raw).reset_index(drop=True)

    dev, test = grouped_split(y, groups, 5, 42)
    tr_rel, valid_rel = grouped_split(y.iloc[dev].reset_index(drop=True),
                                      groups.iloc[dev].reset_index(drop=True), 4, 43)
    train, valid = dev[tr_rel], dev[valid_rel]
    cal_rel, tune_rel = grouped_split(y.iloc[valid].reset_index(drop=True),
                                      groups.iloc[valid].reset_index(drop=True), 2, 44)
    calibration, threshold_set = valid[cal_rel], valid[tune_rel]
    # A further patient-grouped split within training is used only for early stopping.
    fit_rel, early_rel = grouped_split(y.iloc[train].reset_index(drop=True),
                                       groups.iloc[train].reset_index(drop=True), 5, 45)
    fit_idx, early_idx = train[fit_rel], train[early_rel]

    tokenizer = FeatureTokenizer().fit(x.iloc[fit_idx])
    fit_num, fit_cat = tokenizer.transform(x.iloc[fit_idx])
    early_num, early_cat = tokenizer.transform(x.iloc[early_idx])
    cal_num, cal_cat = tokenizer.transform(x.iloc[calibration])
    tune_num, tune_cat = tokenizer.transform(x.iloc[threshold_set])
    test_num, test_cat = tokenizer.transform(x.iloc[test])

    batch = args.batch_size
    fit_loader = make_loader(fit_num, fit_cat, y.iloc[fit_idx], batch, True)
    early_loader = make_loader(early_num, early_cat, y.iloc[early_idx], batch, False)
    cal_loader = make_loader(cal_num, cal_cat, y.iloc[calibration], batch, False)
    tune_loader = make_loader(tune_num, tune_cat, y.iloc[threshold_set], batch, False)
    test_loader = make_loader(test_num, test_cat, y.iloc[test], batch, False)

    positives = max(int(y.iloc[fit_idx].sum()), 1)
    negatives = max(len(fit_idx) - positives, 1)
    model = FTTransformer(len(tokenizer.numeric), tokenizer.cardinalities,
                          args.d_model, args.heads, args.layers, args.dropout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, history, best_epoch, best_val_ap = fit_model(
        model, fit_loader, early_loader, device, args.epochs, args.lr,
        args.patience, negatives / positives)

    cal_logits = predict_logits(model, cal_loader, device)
    tune_logits = predict_logits(model, tune_loader, device)
    test_logits = predict_logits(model, test_loader, device)
    calibrator, tune_prob = sigmoid_calibrate(cal_logits, y.iloc[calibration], tune_logits)
    _, test_prob = sigmoid_calibrate(cal_logits, y.iloc[calibration], test_logits)
    cut = choose_f1_threshold(y.iloc[threshold_set].to_numpy(), tune_prob)
    result = metric_row(y.iloc[test].to_numpy(), test_prob, cut)

    out = Path("reports/transformer_quick" if args.quick else "reports/transformer")
    model_dir = Path("models/transformer_quick" if args.quick else "models/transformer")
    out.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({
        "model": "FT-Transformer", "device": str(device), "best_epoch": best_epoch,
        "early_stopping_validation_average_precision": best_val_ap,
        "cohort": {"encounters": len(raw), "patients": int(groups.nunique()),
                   "positive_rate": float(y.mean()),
                   "split_rows": {"fit": len(fit_idx), "early_stopping": len(early_idx),
                                  "calibration": len(calibration),
                                  "threshold_selection": len(threshold_set), "test": len(test)},
                   "patient_disjoint": True},
        "test_metrics": result,
        "caution": "Exploratory only. Existing repository test partition was previously examined; this is not independent external validation."
    }, indent=2))
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "model_config": {"n_numeric": len(tokenizer.numeric),
                         "cardinalities": tokenizer.cardinalities, "d_model": args.d_model,
                         "n_heads": args.heads, "n_layers": args.layers, "dropout": args.dropout},
        "tokenizer": tokenizer.__dict__,
        "calibrator": calibrator,
        "threshold": cut,
    }, model_dir / "ft_transformer.pt")
    print(json.dumps(result, indent=2))
    print(f"Saved metrics to {out / 'metrics.json'}")
    print(f"Saved model to {model_dir / 'ft_transformer.pt'}")


if __name__ == "__main__":
    main()
