import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .transformer_experiment import (
    FTTransformer,
    FeatureTokenizer,
    features,
)
from .features import EXCLUDE


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        required=True,
        help="Path to independent evaluation CSV"
    )

    parser.add_argument(
        "--checkpoint",
        default="models/transformer/ft_transformer.pt"
    )

    parser.add_argument(
        "--output",
        default="reports/transformer_external"
    )

    args = parser.parse_args()

    # 1. Load independent evaluation data
    raw = pd.read_csv(
        args.data,
        dtype=str,
        keep_default_na=False
    ).drop_duplicates()

    required = {
        "patient_nbr",
        "readmitted",
        "discharge_disposition_id",
    }

    missing = required - set(raw.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    raw = raw[
        ~raw["discharge_disposition_id"].isin(EXCLUDE)
    ].copy()

    raw = raw.reset_index(drop=True)

    y = raw["readmitted"].eq("<30").astype(int).to_numpy()

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Evaluation data must contain both positive and negative cases."
        )

    # 2. Load the previously trained model
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False
    )

    config = checkpoint["model_config"]

    model = FTTransformer(
        n_numeric=config["n_numeric"],
        cardinalities=config["cardinalities"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    # 3. Restore training-fitted preprocessing
    tokenizer = FeatureTokenizer()
    tokenizer.__dict__.update(checkpoint["tokenizer"])

    X = features(raw)

    # Ensure columns follow the exact training order
    X = X.reindex(columns=tokenizer.columns)

    num, cat = tokenizer.transform(X)

    # 4. Generate predictions without retraining
    with torch.no_grad():
        numeric = torch.tensor(
            num, dtype=torch.float32, device=device
        )

        categorical = torch.tensor(
            cat, dtype=torch.long, device=device
        )

        logits = model(numeric, categorical).cpu().numpy()

    # 5. Apply the saved calibration and threshold
    calibrator = checkpoint["calibrator"]

    probabilities = calibrator.predict_proba(
        logits.reshape(-1, 1)
    )[:, 1]

    threshold = float(checkpoint["threshold"])

    predictions = (probabilities >= threshold).astype(int)

    # 6. Calculate final metrics
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    results = {
        "model": "FT-Transformer",
        "evaluation_type": "Independent external evaluation",
        "encounters": len(raw),
        "patients": int(raw["patient_nbr"].nunique()),
        "positive_rate": float(y.mean()),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc_average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "brier": float(brier_score_loss(y, probabilities)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
    }

    # 7. Save evaluation results and predictions
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)

    pd.DataFrame({
        "actual": y,
        "predicted": predictions,
        "probability": probabilities,
    }).to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    print(json.dumps(results, indent=4))
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()