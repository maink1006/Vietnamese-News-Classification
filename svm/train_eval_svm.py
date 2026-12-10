"""Train/evaluate LinearSVC trên đúng TF-IDF mà MLP đang dùng.

- Input : split_data/train.csv, split_data/test.csv,
          vectorization/X_train_tfidf.npz, vectorization/X_test_tfidf.npz
- Không fit lại TF-IDF, không chia lại test set.
- Train 2 phiên bản để so sánh công bằng:
  + train = 4.010 bài (đúng phần train của MLP final)
  + train = 4.718 bài (toàn bộ train)
- Test = 1.180 bài, giống MLP.
"""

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
VAL_FRACTION = 0.15

train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"), encoding="utf-8-sig")
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"), encoding="utf-8-sig")

X_train = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz"))
X_test = load_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz"))

le = LabelEncoder()
y_train = le.fit_transform(train_df["Label"])
y_test = le.transform(test_df["Label"])
class_names = list(le.classes_)

with open(os.path.join(SVM_DIR, "best_params.json"), "r", encoding="utf-8") as f:
    best_params = json.load(f)

split_at = int(X_train.shape[0] * (1 - VAL_FRACTION))
X_tr = X_train[:split_at]
y_tr = y_train[:split_at]

print("=" * 70)
print("TRAIN/Eval LinearSVC")
print("=" * 70)
print(f"Full train : {X_train.shape}")
print(f"Fair train : {X_tr.shape}")
print(f"Test       : {X_test.shape}")
print(f"Classes    : {class_names}")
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


def evaluate(model, X, y, name, train_size, train_time):
    t0 = time.time()
    y_pred = model.predict(X)
    infer_time = time.time() - t0

    acc = accuracy_score(y, y_pred)
    prec_macro = precision_score(y, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y, y_pred, average="macro", zero_division=0)

    prec_weighted = precision_score(y, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y, y_pred, average="weighted", zero_division=0)

    report_dict = classification_report(
        y,
        y_pred,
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

    cm = confusion_matrix(y, y_pred)
    row_sums = cm.sum(axis=1)
    cm_norm = np.divide(
        cm,
        row_sums[:, None],
        out=np.zeros_like(cm, dtype=float),
        where=row_sums[:, None] != 0,
    )

    pairs = top_confusions(cm, class_names)

    row = {
        "Model": name,
        "Train_Size": int(train_size),
        "Accuracy": round(float(acc), 4),
        "Precision_Macro": round(float(prec_macro), 4),
        "Recall_Macro": round(float(rec_macro), 4),
        "F1_Macro": round(float(f1_macro), 4),
        "Precision_Weighted": round(float(prec_weighted), 4),
        "Recall_Weighted": round(float(rec_weighted), 4),
        "F1_Weighted": round(float(f1_weighted), 4),
        "Train_Time_Sec": round(float(train_time), 4),
        "Inference_Time_Sec": round(float(infer_time), 4),
        "C": best_params["C"],
        "Loss": best_params["loss"],
        "Class_Weight": best_params["class_weight"]
        if best_params["class_weight"]
        else "none",
    }
    return row, report_df, cm, cm_norm, pairs, y_pred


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


# 1. Fair model: train trên đúng 4.010 bài như MLP final
model_fair = build_model(best_params)
t0 = time.time()
model_fair.fit(X_tr, y_tr)
fair_train_time = time.time() - t0

row_fair, report_fair, cm_fair, cm_norm_fair, pairs_fair, pred_fair = evaluate(
    model_fair, X_test, y_test, "LinearSVC (train=4,010)", len(y_tr), fair_train_time
)

# 2. Full model: train trên toàn bộ 4.718 bài

model_full = build_model(best_params)
t0 = time.time()
model_full.fit(X_train, y_train)
full_train_time = time.time() - t0

row_full, report_full, cm_full, cm_norm_full, pairs_full, pred_full = evaluate(
    model_full, X_test, y_test, "LinearSVC (train=4,718)", len(y_train), full_train_time
)

# 3. Lưu metrics / report / model
metrics_df = pd.DataFrame([row_fair, row_full])
metrics_path = os.path.join(SVM_DIR, "svm_evaluation_metrics.csv")
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

report_fair_path = os.path.join(SVM_DIR, "svm_classification_report_4010.csv")
report_fair.to_csv(report_fair_path, index=False, encoding="utf-8-sig")

report_full_path = os.path.join(SVM_DIR, "svm_classification_report.csv")
report_full.to_csv(report_full_path, index=False, encoding="utf-8-sig")

joblib.dump(model_full, os.path.join(SVM_DIR, "svm_news_classifier.pkl"))
joblib.dump(model_fair, os.path.join(SVM_DIR, "svm_news_classifier_4010.pkl"))
joblib.dump(le, os.path.join(SVM_DIR, "svm_label_encoder.pkl"))

plot_confusion(
    cm_fair,
    cm_norm_fair,
    "LinearSVC, train=4.010",
    os.path.join(SVM_DIR, "svm_confusion_matrix_4010.png"),
)
plot_confusion(
    cm_full,
    cm_norm_full,
    "LinearSVC, train=4.718",
    os.path.join(SVM_DIR, "svm_confusion_matrix.png"),
)

# 4. So sánh với MLP
mlp_path = os.path.join(ROOT_DIR, "deeplearning", "mlp_evaluation_metrics.csv")
mlp = pd.read_csv(mlp_path, encoding="utf-8-sig")
mlp_row = mlp.iloc[0]

comparison_rows = [
    {
        "Model": mlp_row["Model"],
        "Train_Size": 4010,
        "Accuracy": float(mlp_row["Accuracy"]),
        "Precision_Macro": float(mlp_row["Precision_Macro"]),
        "Recall_Macro": float(mlp_row["Recall_Macro"]),
        "F1_Macro": float(mlp_row["F1_Macro"]),
        "Precision_Weighted": float(mlp_row["Precision_Weighted"]),
        "Recall_Weighted": float(mlp_row["Recall_Weighted"]),
        "F1_Weighted": float(mlp_row["F1_Weighted"]),
        "Train_Time_Sec": float(mlp_row["Train_Time_Sec"]),
        "Inference_Time_Sec": float(mlp_row["Inference_Time_Sec"]),
        "Notes": "MLP final; 4.010 train rows do validation_split=0.15",
    },
    {
        **row_fair,
        "Notes": "LinearSVC công bằng: cùng 4.010 bài với MLP final",
    },
    {
        **row_full,
        "Notes": "LinearSVC full: dùng thêm 708 bài validation cũ để train",
    },
]

comparison_df = pd.DataFrame(comparison_rows)[
    [
        "Model",
        "Train_Size",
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

# 5. In kết quả
print("\n=== KẾT QUẢ SVM TRÊN TẬP TEST ===")
print(metrics_df.to_string(index=False))

print("\n=== BÁO CÁO CHI TIẾT (LinearSVC, train=4.718) ===")
print(classification_report(y_test, pred_full, target_names=class_names, digits=4))

print("=== TOP CẶP NHẦM LẪN (LinearSVC, train=4.718) ===")
for count, pct, true_lbl, pred_lbl in pairs_full:
    print(f"- Thực tế '{true_lbl}' -> dự đoán '{pred_lbl}': {count} bài ({pct:.2f}%)")

print("\n=== TOP CẶP NHẦM LẪN (LinearSVC, train=4.010) ===")
for count, pct, true_lbl, pred_lbl in pairs_fair:
    print(f"- Thực tế '{true_lbl}' -> dự đoán '{pred_lbl}': {count} bài ({pct:.2f}%)")

print("\n=== SO SÁNH VỚI MLP ===")
print(comparison_df.to_string(index=False))

print("\nSaved:")
for p in [
    metrics_path,
    report_fair_path,
    report_full_path,
    comparison_path,
    os.path.join(SVM_DIR, "svm_confusion_matrix.png"),
    os.path.join(SVM_DIR, "svm_confusion_matrix_4010.png"),
    os.path.join(SVM_DIR, "svm_news_classifier.pkl"),
    os.path.join(SVM_DIR, "svm_news_classifier_4010.pkl"),
    os.path.join(SVM_DIR, "svm_label_encoder.pkl"),
]:
    print(" -", p)
