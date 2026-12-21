"""Bổ sung predict_proba cho SVM bằng CalibratedClassifierCV.

- Base: LinearSVC tốt nhất (C=1.0, loss=hinge) đã tune trên val.
- Calibration: sigmoid (Platt scaling), 5-fold stratified CV trên train.
- Test 883 bài chỉ dùng để đánh giá cuối.
- Lưu model calibrated để app dùng khi cần xác suất.
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import load_npz
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

SVM_DIR = Path(__file__).resolve().parent
ROOT = SVM_DIR.parent
SPLIT_DIR = ROOT / "split_data"
VEC_DIR = ROOT / "vectorization"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

train_df = pd.read_csv(SPLIT_DIR / "train.csv", encoding="utf-8-sig")
val_df = pd.read_csv(SPLIT_DIR / "val.csv", encoding="utf-8-sig")
test_df = pd.read_csv(SPLIT_DIR / "test.csv", encoding="utf-8-sig")

X_train = load_npz(VEC_DIR / "X_train_tfidf.npz")
X_val = load_npz(VEC_DIR / "X_val_tfidf.npz")
X_test = load_npz(VEC_DIR / "X_test_tfidf.npz")

le = joblib.load(SVM_DIR / "svm_label_encoder.pkl")
y_train = le.transform(train_df["Label"])
y_val = le.transform(val_df["Label"])
y_test = le.transform(test_df["Label"])
class_names = list(le.classes_)

original = joblib.load(SVM_DIR / "svm_news_classifier.pkl")
base = clone(original)  # LinearSVC chưa fit, cùng tham số đã tune

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
calibrated = CalibratedClassifierCV(
    estimator=base,
    method="sigmoid",
    cv=cv,
)

print("=" * 70)
print("CALIBRATE LinearSVC -> predict_proba")
print("=" * 70)
print(f"Train={X_train.shape} | Val={X_val.shape} | Test={X_test.shape}")
print(f"Base params: {base.get_params()}")

t0 = time.time()
calibrated.fit(X_train, y_train)
train_time = time.time() - t0

t0 = time.time()
proba = calibrated.predict_proba(X_test)
pred = np.argmax(proba, axis=1)
infer_time = time.time() - t0

assert proba.shape == (len(y_test), len(class_names)), proba.shape
assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

acc = accuracy_score(y_test, pred)
prec_macro = precision_score(y_test, pred, average="macro", zero_division=0)
rec_macro = recall_score(y_test, pred, average="macro", zero_division=0)
f1_macro = f1_score(y_test, pred, average="macro", zero_division=0)
prec_weighted = precision_score(y_test, pred, average="weighted", zero_division=0)
rec_weighted = recall_score(y_test, pred, average="weighted", zero_division=0)
f1_weighted = f1_score(y_test, pred, average="weighted", zero_division=0)
test_log_loss = log_loss(y_test, proba, labels=calibrated.classes_)

# Đối chiếu model SVM gốc
orig_metrics = pd.read_csv(SVM_DIR / "svm_evaluation_metrics.csv", encoding="utf-8-sig").iloc[0]

comparison_rows = [
    {
        "Model": "LinearSVC (original)",
        "Accuracy": float(orig_metrics["Accuracy"]),
        "Precision_Macro": float(orig_metrics["Precision_Macro"]),
        "Recall_Macro": float(orig_metrics["Recall_Macro"]),
        "F1_Macro": float(orig_metrics["F1_Macro"]),
        "F1_Weighted": float(orig_metrics["F1_Weighted"]),
        "Test_Log_Loss": np.nan,
        "Has_Predict_Proba": False,
        "Notes": "LinearSVC thuần; chỉ có decision_function",
    },
    {
        "Model": "LinearSVC + sigmoid calibration (CV=5)",
        "Accuracy": round(float(acc), 4),
        "Precision_Macro": round(float(prec_macro), 4),
        "Recall_Macro": round(float(rec_macro), 4),
        "F1_Macro": round(float(f1_macro), 4),
        "F1_Weighted": round(float(f1_weighted), 4),
        "Test_Log_Loss": round(float(test_log_loss), 4),
        "Has_Predict_Proba": True,
        "Notes": "CalibratedClassifierCV(sigmoid), 5-fold stratified CV trên train; dùng cho app khi cần xác suất",
    },
]
comparison_df = pd.DataFrame(comparison_rows)
comparison_path = SVM_DIR / "svm_probability_comparison.csv"
comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")

metrics_row = {
    "Model": "LinearSVC + sigmoid calibration (CV=5)",
    "Train_Size": int(len(y_train)),
    "Val_Size": int(len(y_val)),
    "Test_Size": int(len(y_test)),
    "Accuracy": round(float(acc), 4),
    "Precision_Macro": round(float(prec_macro), 4),
    "Recall_Macro": round(float(rec_macro), 4),
    "F1_Macro": round(float(f1_macro), 4),
    "Precision_Weighted": round(float(prec_weighted), 4),
    "Recall_Weighted": round(float(rec_weighted), 4),
    "F1_Weighted": round(float(f1_weighted), 4),
    "Test_Log_Loss": round(float(test_log_loss), 4),
    "Train_Time_Sec": round(float(train_time), 4),
    "Inference_Time_Sec": round(float(infer_time), 4),
    "Calibration": "sigmoid",
    "CV_Folds": 5,
    "Base_Estimator": "LinearSVC(C=1.0, loss=hinge)",
    "Has_Predict_Proba": True,
}
metrics_df = pd.DataFrame([metrics_row])
metrics_path = SVM_DIR / "svm_calibrated_metrics.csv"
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

report_dict = classification_report(
    y_test,
    pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)
report_df = (
    pd.DataFrame(report_dict)
    .transpose()
    .reset_index()
    .rename(columns={"index": "Class"})
)
report_path = SVM_DIR / "svm_calibrated_classification_report.csv"
report_df.to_csv(report_path, index=False, encoding="utf-8-sig")

cm = confusion_matrix(y_test, pred)
row_sums = cm.sum(axis=1)
cm_norm = np.divide(
    cm,
    row_sums[:, None],
    out=np.zeros_like(cm, dtype=float),
    where=row_sums[:, None] != 0,
)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=axes[0],
)
axes[0].set_title("Confusion Matrix - LinearSVC + sigmoid calibration")
axes[0].set_xlabel("Nhãn dự đoán (Predicted)")
axes[0].set_ylabel("Nhãn thực tế (Actual)")
axes[0].tick_params(axis="x", rotation=25)

sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2%",
    cmap="Oranges",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=axes[1],
)
axes[1].set_title("Confusion Matrix - Tỷ lệ % theo hàng (calibrated SVM)")
axes[1].set_xlabel("Nhãn dự đoán (Predicted)")
axes[1].set_ylabel("Nhãn thực tế (Actual)")
axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
cm_path = SVM_DIR / "svm_calibrated_confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
plt.close()

model_path = SVM_DIR / "svm_calibrated_classifier.pkl"
joblib.dump(calibrated, model_path)

meta = {
    "model_file": model_path.name,
    "estimator": "CalibratedClassifierCV",
    "method": "sigmoid",
    "cv_folds": 5,
    "base_estimator": str(base),
    "classes_encoded": [int(c) for c in calibrated.classes_],
    "label_encoder_file": "svm_label_encoder.pkl",
    "metrics": metrics_row,
}
meta_path = SVM_DIR / "svm_calibrated_metadata.json"
meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

print("\n=== KẾT QUẢ CALIBRATED SVM (TEST 883) ===")
print(metrics_df.to_string(index=False))
print("\n=== SO SÁNH SVM GỐC vs CALIBRATED ===")
print(comparison_df.to_string(index=False))
print("\n=== BÁO CÁO CHI TIẾT ===")
print(classification_report(y_test, pred, target_names=class_names, digits=4))

print("\nKiểm tra xác suất 3 bài test đầu (top-3):")
for i in range(3):
    top = np.argsort(proba[i])[::-1][:3]
    print(
        f" - true={class_names[y_test[i]]:10s} | "
        f"{[(class_names[j], round(float(proba[i, j]), 3)) for j in top]} | "
        f"sum={proba[i].sum():.4f}"
    )

print("\nSaved:")
for p in [
    model_path,
    metrics_path,
    report_path,
    cm_path,
    comparison_path,
    meta_path,
]:
    print(" -", p)

# Load lại kiểm tra
loaded = joblib.load(model_path)
p_loaded = loaded.predict_proba(X_test)
print(
    "\nReload OK; predict_proba shape:",
    p_loaded.shape,
    "| sum(axis=1) ≈ 1:",
    bool(np.allclose(p_loaded.sum(1), 1.0, atol=1e-6)),
)
