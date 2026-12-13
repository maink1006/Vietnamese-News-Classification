
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    log_loss
)
from sklearn.model_selection import train_test_split

# 1. XÁC ĐỊNH ĐƯỜNG DẪN


DL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(DL_DIR)

SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")
VEC_DIR = os.path.join(ROOT_DIR, "vectorization")
MODEL_DIR = os.path.join(ROOT_DIR, "naivebayes")
RESULT_DIR = os.path.join(ROOT_DIR, "Results", "naivebayes")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 2. ĐỌC DỮ LIỆU

train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))

y_train = train_df["Label"]
y_val = val_df["Label"]
y_test = test_df["Label"]

X_train = load_npz(
    os.path.join(VEC_DIR, "X_train_tfidf.npz")
).astype(np.float32)

X_val = load_npz(
    os.path.join(VEC_DIR, "X_val_tfidf.npz")
).astype(np.float32)

X_test = load_npz(
    os.path.join(VEC_DIR, "X_test_tfidf.npz")
).astype(np.float32)


# Kiểm tra kích thước dữ liệu
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_val:", y_val.shape)
print("y_test:", y_test.shape)

assert X_train.shape[0] == len(y_train)
assert X_val.shape[0] == len(y_val)
assert X_test.shape[0] == len(y_test)

assert X_train.shape[1] == X_val.shape[1]
assert X_train.shape[1] == X_test.shape[1]

# 3. LỰA CHỌN SIÊU THAM SỐ ALPHA TRÊN VALIDATION
alpha_values = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

val_results = []

for alpha in alpha_values:

    temp_model = MultinomialNB(alpha=alpha)

    temp_model.fit(X_train, y_train)

    val_pred = temp_model.predict(X_val)
    val_prob = temp_model.predict_proba(X_val)

    val_acc = accuracy_score(y_val, val_pred)

    val_prec_macro = precision_score(
        y_val, val_pred,
        average="macro",
        zero_division=0
    )

    val_rec_macro = recall_score(
        y_val, val_pred,
        average="macro",
        zero_division=0
    )

    val_f1_macro = f1_score(
        y_val, val_pred,
        average="macro",
        zero_division=0
    )

    val_loss = log_loss(
        y_val, val_prob,
        labels=temp_model.classes_
    )

    val_results.append({
        "Alpha": alpha,
        "Val_Accuracy": val_acc,
        "Val_Precision_Macro": val_prec_macro,
        "Val_Recall_Macro": val_rec_macro,
        "Val_F1_Macro": val_f1_macro,
        "Val_Log_Loss": val_loss
    })


val_results_df = pd.DataFrame(val_results)

print("\n===== VALIDATION RESULTS =====")
print(val_results_df.to_string(index=False))

# Lưu kết quả lựa chọn alpha
val_results_df.to_csv(
    os.path.join(RESULT_DIR, "naive_bayes_alpha_comparison.csv"),
    index=False
)

# Chọn alpha có F1 Macro cao nhất
best_alpha = val_results_df.loc[
    val_results_df["Val_F1_Macro"].idxmax(),
    "Alpha"
]

print("\nBest Alpha:", best_alpha)


# 4. KHỞI TẠO VÀ HUẤN LUYỆN MÔ HÌNH CUỐI CÙNG
nb_model = MultinomialNB(alpha=best_alpha)

start_train = time.perf_counter()

nb_model.fit(X_train, y_train)

train_time = time.perf_counter() - start_train

# 5. DỰ ĐOÁN VÀ TÍNH THỜI GIAN INFERENCE

start_infer = time.perf_counter()

y_pred = nb_model.predict(X_test)

infer_time = time.perf_counter() - start_infer

# Xác suất dự đoán trên ba tập
train_prob = nb_model.predict_proba(X_train)
val_prob = nb_model.predict_proba(X_val)
y_prob = nb_model.predict_proba(X_test)
# 6. TÍNH CÁC CHỈ SỐ ĐÁNH GIÁ
# Validation
val_pred = nb_model.predict(X_val)

val_acc = accuracy_score(y_val, val_pred)

val_prec_macro = precision_score(
    y_val, val_pred,
    average="macro",
    zero_division=0
)

val_rec_macro = recall_score(
    y_val, val_pred,
    average="macro",
    zero_division=0
)

val_f1_macro = f1_score(
    y_val, val_pred,
    average="macro",
    zero_division=0
)

val_loss = log_loss(
    y_val, val_prob,
    labels=nb_model.classes_
)


# Test
acc = accuracy_score(y_test, y_pred)

prec_macro = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

rec_macro = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

prec_weighted = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

rec_weighted = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

test_loss = log_loss(
    y_test, y_prob,
    labels=nb_model.classes_
)

train_loss = log_loss(
    y_train, train_prob,
    labels=nb_model.classes_
)

# 7. LƯU BẢNG TỔNG HỢP METRICS
metrics_result = {
    "Model": "Multinomial Naive Bayes",
    "Architecture": f"MultinomialNB(alpha={best_alpha})",
    "Best_Alpha": float(best_alpha),

    "Val_Accuracy": round(float(val_acc), 4),
    "Val_Precision_Macro": round(float(val_prec_macro), 4),
    "Val_Recall_Macro": round(float(val_rec_macro), 4),
    "Val_F1_Macro": round(float(val_f1_macro), 4),
    "Val_Log_Loss": round(float(val_loss), 4),

    "Accuracy": round(float(acc), 4),
    "Precision_Macro": round(float(prec_macro), 4),
    "Recall_Macro": round(float(rec_macro), 4),
    "F1_Macro": round(float(f1_macro), 4),

    "Precision_Weighted": round(float(prec_weighted), 4),
    "Recall_Weighted": round(float(rec_weighted), 4),
    "F1_Weighted": round(float(f1_weighted), 4),

    "Train_Time_Sec": round(float(train_time), 4),
    "Inference_Time_Sec": round(float(infer_time), 4),

    "Train_Log_Loss": round(float(train_loss), 4),
    "Test_Log_Loss": round(float(test_loss), 4)
}

metrics_df = pd.DataFrame([metrics_result])

print("\n===== MODEL EVALUATION =====")
print(metrics_df.T.to_string(header=False))

metrics_df.to_csv(
    os.path.join(RESULT_DIR, "naive_bayes_metrics.csv"),
    index=False
)

# 8. CLASSIFICATION REPORT THEO TỪNG DANH MỤC
report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

report_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "naive_bayes_classification_report.csv"
    ),
    index=True
)
# 9. CONFUSION MATRIX
labels = nb_model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "naive_bayes_confusion_matrix.csv"
    )
)

plt.figure(figsize=(11, 8))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.colorbar()

ticks = np.arange(len(labels))

plt.xticks(ticks, labels, rotation=45, ha="right")
plt.yticks(ticks, labels)

threshold = cm.max() / 2 if cm.size else 0

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, format(cm[i, j], "d"),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black"
        )

plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "naive_bayes_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# 10. LEARNING CURVE: ACCURACY VÀ LOG LOSS

fractions = [0.2, 0.4, 0.6, 0.8, 1.0]

train_sizes = []
train_accuracies = []
val_accuracies = []
train_losses = []
val_losses = []

classes = nb_model.classes_

for fraction in fractions:

    n_samples = max(
        len(classes),
        int(len(y_train) * fraction)
    )

    n_samples = min(n_samples, len(y_train))

    if n_samples == len(y_train):

        indices = np.arange(len(y_train))

    else:

        indices, _ = train_test_split(
            np.arange(len(y_train)),
            train_size=n_samples,
            stratify=y_train,
            random_state=42
        )

    X_subset = X_train[indices]
    y_subset = y_train.iloc[indices]

    # Sử dụng alpha đã lựa chọn từ Validation
    temp_model = MultinomialNB(alpha=best_alpha)

    temp_model.fit(X_subset, y_subset)

    # Accuracy
    train_pred = temp_model.predict(X_subset)
    val_pred = temp_model.predict(X_val)

    train_acc = accuracy_score(y_subset, train_pred)
    val_acc_curve = accuracy_score(y_val, val_pred)

    # Log Loss
    train_prob_curve = temp_model.predict_proba(X_subset)
    val_prob_curve = temp_model.predict_proba(X_val)

    train_logloss = log_loss(
        y_subset,
        train_prob_curve,
        labels=classes
    )

    val_logloss = log_loss(
        y_val,
        val_prob_curve,
        labels=classes
    )

    # Lưu kết quả
    train_sizes.append(n_samples)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc_curve)

    train_losses.append(train_logloss)
    val_losses.append(val_logloss)
# 11. VẼ BIỂU ĐỒ ACCURACY VÀ LOG LOSS
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(
    train_sizes,
    train_accuracies,
    marker="o",
    label="Train Accuracy"
)

axes[0].plot(
    train_sizes,
    val_accuracies,
    marker="o",
    label="Validation Accuracy"
)

axes[0].set_title("Learning Curve - Accuracy")
axes[0].set_xlabel("Number of Training Samples")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)


# Log Loss
axes[1].plot(
    train_sizes,
    train_losses,
    marker="o",
    label="Train Log Loss"
)

axes[1].plot(
    train_sizes,
    val_losses,
    marker="o",
    label="Validation Log Loss"
)

axes[1].set_title("Learning Curve - Log Loss")
axes[1].set_xlabel("Number of Training Samples")
axes[1].set_ylabel("Log Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "naive_bayes_learning_curve.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 12. LƯU MÔ HÌNH

model_path = os.path.join(
    MODEL_DIR,
    "naive_bayes_model.pkl"
)

joblib.dump(nb_model, model_path)

print("\nModel saved successfully!")
print("Best Alpha:", best_alpha)
print("Model path:", model_path)
print("Results path:", RESULT_DIR)
