"""Train lại Logistic Regression tốt nhất và lưu model để app load.

Cấu hình được chọn từ notebook: C=10, class_weight=None, max_iter=1000,
random_state=42. Model dùng ma trận TF-IDF 10.000 feature chung và nhãn
dạng chuỗi (model.classes_ chứa tên 8 nhãn, không cần LabelEncoder).
"""

import json

import joblib
import pandas as pd
from pathlib import Path
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
SPLIT_DIR = ROOT / "split_data"
VEC_DIR = ROOT / "vectorization"

BEST_C = 10.0
BEST_CLASS_WEIGHT = None
MAX_ITER = 1000
RANDOM_STATE = 42

train_df = pd.read_csv(SPLIT_DIR / "train.csv", encoding="utf-8-sig")
val_df = pd.read_csv(SPLIT_DIR / "val.csv", encoding="utf-8-sig")
test_df = pd.read_csv(SPLIT_DIR / "test.csv", encoding="utf-8-sig")

X_train = load_npz(VEC_DIR / "X_train_tfidf.npz")
X_val = load_npz(VEC_DIR / "X_val_tfidf.npz")
X_test = load_npz(VEC_DIR / "X_test_tfidf.npz")

y_train = train_df["Label"]
y_val = val_df["Label"]
y_test = test_df["Label"]

print(f"Train={X_train.shape} | Val={X_val.shape} | Test={X_test.shape}")

model = LogisticRegression(
    C=BEST_C,
    class_weight=BEST_CLASS_WEIGHT,
    max_iter=MAX_ITER,
    random_state=RANDOM_STATE,
)
model.fit(X_train, y_train)


def evaluate(X, y):
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    return {
        "Accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "Precision_Macro": round(
            float(precision_score(y, y_pred, average="macro", zero_division=0)), 4
        ),
        "Recall_Macro": round(
            float(recall_score(y, y_pred, average="macro", zero_division=0)), 4
        ),
        "F1_Macro": round(
            float(f1_score(y, y_pred, average="macro", zero_division=0)), 4
        ),
        "F1_Weighted": round(
            float(f1_score(y, y_pred, average="weighted", zero_division=0)), 4
        ),
        "Log_Loss": round(float(log_loss(y, y_proba, labels=model.classes_)), 4),
    }


val_metrics = evaluate(X_val, y_val)
test_metrics = evaluate(X_test, y_test)

print("Val :", val_metrics)
print("Test:", test_metrics)

# Đối chiếu với kết quả notebook đã lưu
old_path = BASE_DIR / "test_result.csv"
if old_path.exists():
    old = pd.read_csv(old_path, encoding="utf-8-sig").iloc[0]
    print(
        "Notebook test_result.csv:",
        f"Accuracy={float(old['Accuracy'])}, F1_Macro={float(old['F1_Macro'])}",
    )

model_path = BASE_DIR / "logistic_regression_model.pkl"
joblib.dump(model, model_path)

meta = {
    "model_file": model_path.name,
    "estimator": "LogisticRegression",
    "C": BEST_C,
    "class_weight": BEST_CLASS_WEIGHT,
    "max_iter": MAX_ITER,
    "random_state": RANDOM_STATE,
    "n_features": int(X_train.shape[1]),
    "classes": [str(c) for c in model.classes_],
    "val_metrics": val_metrics,
    "test_metrics": test_metrics,
}
meta_path = BASE_DIR / "logistic_regression_metadata.json"
meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

print("\nSaved model:", model_path)
print("Saved metadata:", meta_path)

# Kiểm tra load lại và predict thử 5 dòng test
loaded = joblib.load(model_path)
sample = loaded.predict(X_test[:5])
print("Reload OK; sample predictions:", list(sample))
print("True labels:", list(y_test.iloc[:5]))
