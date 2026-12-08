import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import load_npz
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Input, Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
tf.keras.utils.set_random_seed(42)

DL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(DL_DIR)
SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")
VEC_DIR = os.path.join(ROOT_DIR, "vectorization")

train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))

X_train = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz")).astype(np.float32).toarray()
X_test = load_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz")).astype(np.float32).toarray()

le = LabelEncoder()
y_train = le.fit_transform(train_df["Label"])
y_test = le.transform(test_df["Label"])
class_names = list(le.classes_)
num_classes = len(class_names)

with open(os.path.join(DL_DIR, "best_params.json"), "r", encoding="utf-8") as f:
    best_cfg = json.load(f)

print(f"Training optimal model: {best_cfg['name']} | {best_cfg}")

model = Sequential([Input(shape=(X_train.shape[1],))])
for units in best_cfg["layers"]:
    model.add(Dense(units, activation="relu"))
    model.add(Dropout(best_cfg["dropout"]))
model.add(Dense(num_classes, activation="softmax"))

model.compile(
    optimizer=Adam(learning_rate=best_cfg["lr"]),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)

start_train = time.time()
history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=25,
    batch_size=best_cfg["batch_size"],
    callbacks=[early_stop],
    verbose=1
)
train_time = round(time.time() - start_train, 2)

model.save(os.path.join(DL_DIR, "mlp_news_classifier.keras"))

start_infer = time.time()
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
infer_time = round(time.time() - start_infer, 4)

# Tính toán đầy đủ các độ đo đánh giá
acc = accuracy_score(y_test, y_pred)
prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

# 1. Lưu bảng chỉ số tổng hợp ra CSV để so sánh với các mô hình khác
summary_metrics = pd.DataFrame([{
    "Model": f"MLP ({best_cfg['name']})",
    "Architecture": str(best_cfg["layers"]),
    "Accuracy": round(float(acc), 4),
    "Precision_Macro": round(float(prec_macro), 4),
    "Recall_Macro": round(float(rec_macro), 4),
    "F1_Macro": round(float(f1_macro), 4),
    "Precision_Weighted": round(float(prec_weighted), 4),
    "Recall_Weighted": round(float(rec_weighted), 4),
    "F1_Weighted": round(float(f1_weighted), 4),
    "Train_Time_Sec": train_time,
    "Inference_Time_Sec": infer_time
}])

metrics_csv_path = os.path.join(DL_DIR, "mlp_evaluation_metrics.csv")
summary_metrics.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")

# 2. Lưu bảng báo cáo chi tiết từng chuyên mục ra CSV
report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={"index": "Class"})
report_csv_path = os.path.join(DL_DIR, "mlp_classification_report.csv")
report_df.to_csv(report_csv_path, index=False, encoding="utf-8-sig")

print("\n=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH MLP TRÊN TẬP TEST ===")
print(summary_metrics.to_string(index=False))

print("\n=== BÁO CÁO CHI TIẾT TỪNG CHUYÊN MỤC ===")
print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

# Phân tích các cặp chuyên mục hay bị nhầm lẫn nhất
cm = confusion_matrix(y_test, y_pred)
cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

confused_pairs = []
for i in range(num_classes):
    for j in range(num_classes):
        if i != j and cm[i, j] > 0:
            confused_pairs.append((cm[i, j], cm_norm[i, j] * 100, class_names[i], class_names[j]))

confused_pairs.sort(reverse=True)
print("=== TOP CÁC CẶP CHUYÊN MỤC HAY NHẦM LẪN NHẤT ===")
for count, pct, true_lbl, pred_lbl in confused_pairs[:6]:
    print(f"- Thực tế '{true_lbl}' bị dự đoán nhầm thành '{pred_lbl}': {count} bài ({pct:.2f}%)")

# Vẽ Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names, ax=axes[0]
)
axes[0].set_title(f"Confusion Matrix - Số lượng bài ({best_cfg['name']})")
axes[0].set_xlabel("Nhãn dự đoán (Predicted)")
axes[0].set_ylabel("Nhãn thực tế (Actual)")
axes[0].tick_params(axis="x", rotation=25)

sns.heatmap(
    cm_norm, annot=True, fmt=".2%", cmap="Oranges",
    xticklabels=class_names, yticklabels=class_names, ax=axes[1]
)
axes[1].set_title(f"Confusion Matrix - Tỷ lệ % theo hàng ({best_cfg['name']})")
axes[1].set_xlabel("Nhãn dự đoán (Predicted)")
axes[1].set_ylabel("Nhãn thực tế (Actual)")
axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
cm_path = os.path.join(DL_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=300)
plt.close()

# Vẽ biểu đồ Loss & Accuracy qua các Epoch
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"], label="Train Loss")
axes[0].plot(history.history["val_loss"], label="Val Loss")
axes[0].set_title("Training vs Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["accuracy"], label="Train Accuracy")
axes[1].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[1].set_title("Training vs Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
hist_path = os.path.join(DL_DIR, "training_history.png")
plt.savefig(hist_path, dpi=300)
plt.close()

print(f"\nSaved summary metrics to: {metrics_csv_path}")
print(f"Saved detailed class report to: {report_csv_path}")
print(f"Saved Confusion Matrix to: {cm_path}")
print(f"Saved Training History to: {hist_path}")