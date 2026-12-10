"""Tune LinearSVC trên đúng ma trận TF-IDF mà MLP đang dùng.

- Input : split_data/train.csv + vectorization/X_train_tfidf.npz
- Không fit lại TF-IDF, không chia lại train/test.
- Validation: 15% cuối của train.csv, đúng partition
  `validation_split=0.15` mà train_eval_mlp.py dùng.
- Chọn cấu hình theo F1-macro trên validation.
"""

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SVM_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SVM_DIR)
SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")
VEC_DIR = os.path.join(ROOT_DIR, "vectorization")

SEED = 42
VAL_FRACTION = 0.15

train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"), encoding="utf-8-sig")
X_train = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz"))

le = LabelEncoder()
y_train = le.fit_transform(train_df["Label"])
class_names = list(le.classes_)

split_at = int(X_train.shape[0] * (1 - VAL_FRACTION))
X_tr, X_val = X_train[:split_at], X_train[split_at:]
y_tr, y_val = y_train[:split_at], y_train[split_at:]

print("=" * 70)
print("TUNE LinearSVC")
print("=" * 70)
print(f"Train : {X_tr.shape}")
print(f"Val   : {X_val.shape}")
print(f"Classes: {class_names}")

CONFIGS = []
for C in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
    for loss in ["squared_hinge", "hinge"]:
        for class_weight in [None, "balanced"]:
            CONFIGS.append(
                {
                    "name": f"LinearSVC_C{C}_{loss}_{'balanced' if class_weight else 'none'}",
                    "C": C,
                    "loss": loss,
                    "class_weight": class_weight,
                }
            )

results = []
for cfg in CONFIGS:
    model = LinearSVC(
        C=cfg["C"],
        loss=cfg["loss"],
        class_weight=cfg["class_weight"],
        dual=True,
        tol=1e-4,
        max_iter=20000,
        random_state=SEED,
    )

    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_val)
    infer_time = time.time() - t0

    n_iter = getattr(model, "n_iter_", None)
    n_iter = int(np.max(n_iter)) if n_iter is not None else -1

    results.append(
        {
            "Model": cfg["name"],
            "C": cfg["C"],
            "Loss": cfg["loss"],
            "Class_Weight": cfg["class_weight"] if cfg["class_weight"] else "none",
            "Accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
            "Precision_Macro": round(
                float(precision_score(y_val, y_pred, average="macro", zero_division=0)), 4
            ),
            "Recall_Macro": round(
                float(recall_score(y_val, y_pred, average="macro", zero_division=0)), 4
            ),
            "F1_Macro": round(
                float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 4
            ),
            "Precision_Weighted": round(
                float(precision_score(y_val, y_pred, average="weighted", zero_division=0)), 4
            ),
            "Recall_Weighted": round(
                float(recall_score(y_val, y_pred, average="weighted", zero_division=0)), 4
            ),
            "F1_Weighted": round(
                float(f1_score(y_val, y_pred, average="weighted", zero_division=0)), 4
            ),
            "Train_Time_Sec": round(train_time, 4),
            "Inference_Time_Sec": round(infer_time, 4),
            "N_Iter": n_iter,
        }
    )

    print(
        f"{cfg['name']:45s} "
        f"acc={results[-1]['Accuracy']:.4f} "
        f"f1_macro={results[-1]['F1_Macro']:.4f} "
        f"f1_weighted={results[-1]['F1_Weighted']:.4f} "
        f"({train_time:.2f}s)"
    )

results_df = pd.DataFrame(results).sort_values(
    by=["F1_Macro", "Accuracy"], ascending=False
).reset_index(drop=True)

csv_path = os.path.join(SVM_DIR, "tuning_comparison.csv")
results_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

best_row = results_df.iloc[0]
best_cfg = next(c for c in CONFIGS if c["name"] == best_row["Model"])

best_params = {
    "name": best_cfg["name"],
    "C": best_cfg["C"],
    "loss": best_cfg["loss"],
    "class_weight": best_cfg["class_weight"],
    "best_f1_macro": float(best_row["F1_Macro"]),
    "best_accuracy": float(best_row["Accuracy"]),
    "train_size": int(len(y_tr)),
    "val_size": int(len(y_val)),
    "seed": SEED,
}

json_path = os.path.join(SVM_DIR, "best_params.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=4, ensure_ascii=False)

print("\n" + "=" * 70)
print("TOP 10 CẤU HÌNH")
print("=" * 70)
print(results_df.head(10).to_string(index=False))

print("\nBest:", best_params)
print(f"Saved: {csv_path}")
print(f"Saved: {json_path}")
