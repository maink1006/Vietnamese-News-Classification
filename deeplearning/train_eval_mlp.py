import os
import sys
import json
import joblib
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

tf.keras.utils.set_random_seed(42)

MLP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(MLP_DIR)
SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")
VEC_DIR = os.path.join(ROOT_DIR, "vectorization")

# 1. Đọc bộ tham số tối ưu từ best_params.json
best_params_path = os.path.join(MLP_DIR, "best_params.json")
if not os.path.exists(best_params_path):
    raise FileNotFoundError(
        f"Không tìm thấy {best_params_path}. Vui lòng chạy tune_mlp.py trước!"
    )

with open(best_params_path, "r", encoding="utf-8") as f:
    best_cfg = json.load(f)

print(f"Đang sử dụng cấu hình tối ưu: {best_cfg['name']}")
print(
    f"  Layers={best_cfg['layers']} | Dropout={best_cfg['dropout']} | "
    f"LR={best_cfg['lr']} | Batch_Size={best_cfg['batch_size']}\n"
)

# 2. Đọc nhãn từ split_data (train, val, test)
train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))

# 3. Đọc ma trận TF-IDF đã cập nhật từ vectorization
X_tr = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz")).astype(np.float32).toarray()
X_val = load_npz(os.path.join(VEC_DIR, "X_val_tfidf.npz")).astype(np.float32).toarray()
X_test = load_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz")).astype(np.float32).toarray()

# 4. Mã hóa nhãn đồng nhất theo tập train
le = LabelEncoder()
y_tr = le.fit_transform(train_df["Label"])
y_val = le.transform(val_df["Label"])
y_test = le.transform(test_df["Label"])
num_classes = len(le.classes_)

print(f"Đã tải dữ liệu: Train={X_tr.shape}, Val={X_val.shape}, Test={X_test.shape}, Số lớp={num_classes}\n")

# 5. Xây dựng và huấn luyện mô hình MLP tối ưu
def build_mlp(input_dim, num_classes, layers, dropout, lr):
    model = Sequential([Input(shape=(input_dim,))])
    for units in layers:
        model.add(Dense(units, activation="relu"))
        model.add(Dropout(dropout))
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(42)

model = build_mlp(
    X_tr.shape[1],
    num_classes,
    best_cfg["layers"],
    best_cfg["dropout"],
    best_cfg["lr"],
)

early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

print("Bắt đầu huấn luyện mô hình cuối cùng...")
history = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=best_cfg["batch_size"],
    callbacks=[early_stop],
    verbose=1,
)

# 6. Đánh giá trên tập Test
y_test_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

acc = accuracy_score(y_test, y_test_pred)
prec_macro = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
rec_macro = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
f1_macro = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
f1_weighted = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)

print("\n=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH MLP TRÊN TẬP TEST ===")
print(f"Accuracy         : {acc:.4f}")
print(f"Precision (Macro): {prec_macro:.4f}")
print(f"Recall (Macro)   : {rec_macro:.4f}")
print(f"F1-Score (Macro) : {f1_macro:.4f}")
print(f"F1-Score (Weight): {f1_weighted:.4f}\n")

report = classification_report(
    y_test, y_test_pred, target_names=le.classes_, digits=4, zero_division=0
)
print(report)

# 7. Lưu model, label encoder và kết quả đánh giá
model_path = os.path.join(MLP_DIR, "best_mlp_model.keras")
le_path = os.path.join(MLP_DIR, "label_encoder.pkl")
report_path = os.path.join(MLP_DIR, "classification_report.txt")

model.save(model_path)
joblib.dump(le, le_path)

with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"Model: {best_cfg['name']}\n")
    f.write(f"Params: {json.dumps(best_cfg, ensure_ascii=False)}\n\n")
    f.write(f"Accuracy         : {acc:.4f}\n")
    f.write(f"Precision (Macro): {prec_macro:.4f}\n")
    f.write(f"Recall (Macro)   : {rec_macro:.4f}\n")
    f.write(f"F1-Score (Macro) : {f1_macro:.4f}\n")
    f.write(f"F1-Score (Weight): {f1_weighted:.4f}\n\n")
    f.write(report)

# 8. Vẽ và lưu Learning Curve (Loss & Accuracy)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Train Loss", marker="o")
plt.plot(history.history["val_loss"], label="Val Loss", marker="o")
plt.title(f"Loss Curve - {best_cfg['name']}")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
plt.plot(history.history["val_accuracy"], label="Val Accuracy", marker="o")
plt.title(f"Accuracy Curve - {best_cfg['name']}")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

lc_path = os.path.join(MLP_DIR, "learning_curve.png")
plt.tight_layout()
plt.savefig(lc_path, dpi=150)
plt.close()

# 9. Vẽ và lưu Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_,
)
plt.title(f"Confusion Matrix (Test Set) - {best_cfg['name']}")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

cm_path = os.path.join(MLP_DIR, "confusion_matrix.png")
plt.tight_layout()
plt.savefig(cm_path, dpi=150)
plt.close()

print("Đã lưu toàn bộ kết quả tại thư mục deeplearning/:")
print(f"  - Model             : {model_path}")
print(f"  - Label Encoder     : {le_path}")
print(f"  - Report            : {report_path}")
print(f"  - Learning Curve    : {lc_path}")
print(f"  - Confusion Matrix  : {cm_path}")