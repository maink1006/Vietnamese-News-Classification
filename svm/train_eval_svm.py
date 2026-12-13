import json
import os
import sys
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

SVM_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SVM_DIR)
SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")
VEC_DIR = os.path.join(ROOT_DIR, "vectorization")

SEED = 42

train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"), encoding="utf-8-sig")
val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"), encoding="utf-8-sig")
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"), encoding="utf-8-sig")

X_train = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz"))
X_val = load_npz(os.path.join(VEC_DIR, "X_val_tfidf.npz"))
X_test = load_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz"))

le = LabelEncoder()
y_train = le.fit_transform(train_df["Label"])
y_val = le.transform(val_df["Label"])
y_test = le.transform(test_df["Label"])
class_names = list(le.classes_)

with open(os.path.join(SVM_DIR, "best_params.json"), "r", encoding="utf-8") as f:
    best_params = json.load(f)

print("=" * 70)
print("TRAIN/EVAL LinearSVC — SPLIT CANONICAL 70/15/15")
print("=" * 70)
print(f"Train : {X_train.shape}")
print(f"Val   : {X_val.shape}")
print(f"Test  : {X_test.shape}")
print(f"Classes: {class_names}")
print(f"Best params: {best_params}")


def build_model(params):
    return LinearSVC(
        C=params["C"],
        loss=params["loss"],
        class_weight=params["class_weight"],
        dual=True,
        tol=1e-4,
        max_iter=20000,
        random_state=SEED,
    )


def top_confusions(cm, names, k=6):
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    (
                        int(cm[i, j]),
                        float(cm[i, j] / cm[i].sum() * 100),
                        names[i],
                        names[j],
                    )
                )
    pairs.sort(reverse=True)
    return pairs[:k]


def compute_metrics(y, y_pred):
    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision_Macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "Recall_Macro": recall_score(y, y_pred, average="macro", zero_division=0),
        "F1_Macro": f1_score(y, y_pred, average="macro", zero_division=0),
        "Precision_Weighted": precision_score(
            y, y_pred, average="weighted", zero_division=0
        ),
        "Recall_Weighted": recall_score(y, y_pred, average="weighted", zero_division=0),
        "F1_Weighted": f1_score(y, y_pred, average="weighted", zero_division=0),
    }


def plot_confusion(cm, cm_norm, subtitle, path):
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
    axes[0].set_title(f"Confusion Matrix - Số lượng bài ({subtitle})")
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
    axes[1].set_title(f"Confusion Matrix - Tỷ lệ % theo hàng ({subtitle})")
    axes[1].set_xlabel("Nhãn dự đoán (Predicted)")
    axes[1].set_ylabel("Nhãn thực tế (Actual)")
    axes[1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


model = build_model(best_params)

t0 = time.time()
model.fit(X_train, y_train)
train_time = time.time() - t0


t0 = time.time()
y_val_pred = model.predict(X_val)
val_infer_time = time.time() - t0
val_metrics = compute_metrics(y_val, y_val_pred)

t0 = time.time()
y_test_pred = model.predict(X_test)
test_infer_time = time.time() - t0
test_metrics = compute_metrics(y_test, y_test_pred)

report_dict = classification_report(
    y_test,
    y_test_pred,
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

cm = confusion_matrix(y_test, y_test_pred)
row_sums = cm.sum(axis=1)
cm_norm = np.divide(
    cm,
    row_sums[:, None],
    out=np.zeros_like(cm, dtype=float),
    where=row_sums[:, None] != 0,
)
pairs = top_confusions(cm, class_names)

metrics_row = {
    "Model": "LinearSVC (train=4,129)",
    "Train_Size": int(len(y_train)),
    "Val_Size": int(len(y_val)),
    "Test_Size": int(len(y_test)),
    "Accuracy": round(float(test_metrics["Accuracy"]), 4),
    "Precision_Macro": round(float(test_metrics["Precision_Macro"]), 4),
    "Recall_Macro": round(float(test_metrics["Recall_Macro"]), 4),
    "F1_Macro": round(float(test_metrics["F1_Macro"]), 4),
    "Precision_Weighted": round(float(test_metrics["Precision_Weighted"]), 4),
    "Recall_Weighted": round(float(test_metrics["Recall_Weighted"]), 4),
    "F1_Weighted": round(float(test_metrics["F1_Weighted"]), 4),
    "Val_Accuracy": round(float(val_metrics["Accuracy"]), 4),
    "Val_F1_Macro": round(float(val_metrics["F1_Macro"]), 4),
    "Train_Time_Sec": round(float(train_time), 4),
    "Inference_Time_Sec": round(float(test_infer_time), 4),
    "C": best_params["C"],
    "Loss": best_params["loss"],
    "Class_Weight": best_params["class_weight"]
    if best_params["class_weight"]
    else "none",
}
metrics_df = pd.DataFrame([metrics_row])

# ------------------------------------------------------------------
# 3. Lưu metrics / report / model / hình
# ------------------------------------------------------------------
metrics_path = os.path.join(SVM_DIR, "svm_evaluation_metrics.csv")
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

report_path = os.path.join(SVM_DIR, "svm_classification_report.csv")
report_df.to_csv(report_path, index=False, encoding="utf-8-sig")

joblib.dump(model, os.path.join(SVM_DIR, "svm_news_classifier.pkl"))
joblib.dump(le, os.path.join(SVM_DIR, "svm_label_encoder.pkl"))

plot_confusion(
    cm,
    cm_norm,
    "LinearSVC, train=4.129",
    os.path.join(SVM_DIR, "svm_confusion_matrix.png"),
)


comparison_df = pd.DataFrame(
    [
        {
            **metrics_row,
            "Notes": (
                "LinearSVC: 4.129 train, 886 val, 883 test. "
                "MLP chưa ghép vì metrics MLP hiện vẫn là test 1.180 cũ."
            ),
        }
    ]
)[
    [
        "Model",
        "Train_Size",
        "Val_Size",
        "Test_Size",
        "Accuracy",
        "Precision_Macro",
        "Recall_Macro",
        "F1_Macro",
        "Precision_Weighted",
        "Recall_Weighted",
        "F1_Weighted",
        "Train_Time_Sec",
        "Inference_Time_Sec",
        "Notes",
    ]
]

comparison_path = os.path.join(SVM_DIR, "model_comparison.csv")
comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")


print("\n=== VAL (886 bài) ===")
print(
    f"Accuracy={val_metrics['Accuracy']:.4f} | "
    f"F1_macro={val_metrics['F1_Macro']:.4f} | "
    f"F1_weighted={val_metrics['F1_Weighted']:.4f} "
    f"({val_infer_time:.4f}s)"
)

print("\n=== TEST (883 bài) ===")
print(metrics_df.to_string(index=False))

print("\n=== BÁO CÁO CHI TIẾT TỪNG LỚP (TEST) ===")
print(classification_report(y_test, y_test_pred, target_names=class_names, digits=4))

print("=== TOP CẶP NHẦM LẪN (TEST) ===")
for count, pct, true_lbl, pred_lbl in pairs:
    print(f"- Thực tế '{true_lbl}' -> dự đoán '{pred_lbl}': {count} bài ({pct:.2f}%)")

print("\n=== BẢNG KẾT QUẢ SVM ===")
print(comparison_df.to_string(index=False))

print("\nSaved:")
for p in [
    metrics_path,
    report_path,
    comparison_path,
    os.path.join(SVM_DIR, "svm_confusion_matrix.png"),
    os.path.join(SVM_DIR, "svm_news_classifier.pkl"),
    os.path.join(SVM_DIR, "svm_label_encoder.pkl"),
]:
    print(" -", p)
