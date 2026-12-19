import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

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

# 1. Đọc nhãn từ split_data (train, val, test)
train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))

# 2. Đọc ma trận TF-IDF đã được cập nhật từ vectorization
X_tr = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz")).astype(np.float32).toarray()
X_val = load_npz(os.path.join(VEC_DIR, "X_val_tfidf.npz")).astype(np.float32).toarray()
X_test = load_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz")).astype(np.float32).toarray()

# 3. Mã hóa nhãn đồng nhất theo tập train
le = LabelEncoder()
y_tr = le.fit_transform(train_df["Label"])
y_val = le.transform(val_df["Label"])
y_test = le.transform(test_df["Label"])
num_classes = len(le.classes_)

print(f"Đã tải dữ liệu: Train={X_tr.shape}, Val={X_val.shape}, Test={X_test.shape}, Số lớp={num_classes}\n")

configs = [
    {"name": "MLP_2L_Small",   "layers": [128, 64],       "dropout": 0.3, "lr": 1e-3, "batch_size": 64},
    {"name": "MLP_2L_Medium",  "layers": [256, 128],      "dropout": 0.4, "lr": 1e-3, "batch_size": 64},
    {"name": "MLP_2L_Large",   "layers": [512, 256],      "dropout": 0.5, "lr": 1e-3, "batch_size": 64},
    {"name": "MLP_3L_Medium",  "layers": [256, 128, 64],  "dropout": 0.4, "lr": 1e-3, "batch_size": 64},
    {"name": "MLP_3L_Large",   "layers": [512, 256, 128], "dropout": 0.5, "lr": 5e-4, "batch_size": 64},
    {"name": "MLP_2L_Batch32", "layers": [256, 128],      "dropout": 0.5, "lr": 5e-4, "batch_size": 32},
]

def build_mlp(input_dim, num_classes, layers, dropout, lr):
    model = Sequential([Input(shape=(input_dim,))])
    for units in layers:
        model.add(Dense(units, activation="relu"))
        model.add(Dropout(dropout))
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

results = []

for cfg in configs:
    print(f"Training {cfg['name']} | layers={cfg['layers']} | dropout={cfg['dropout']} | lr={cfg['lr']}...")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    model = build_mlp(X_tr.shape[1], num_classes, cfg["layers"], cfg["dropout"], cfg["lr"])
    early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=cfg["batch_size"],
        callbacks=[early_stop],
        verbose=0
    )

    y_val_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    y_test_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    results.append({
        "Model": cfg["name"],
        "Hidden_Layers": str(cfg["layers"]),
        "Dropout": cfg["dropout"],
        "Learning_Rate": cfg["lr"],
        "Batch_Size": cfg["batch_size"],
        "Best_Epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "Val_Loss": round(float(np.min(history.history["val_loss"])), 4),
        "Accuracy": round(float(accuracy_score(y_val, y_val_pred)), 4),
        "Precision_Macro": round(float(precision_score(y_val, y_val_pred, average="macro", zero_division=0)), 4),
        "Recall_Macro": round(float(recall_score(y_val, y_val_pred, average="macro", zero_division=0)), 4),
        "F1_Macro": round(float(f1_score(y_val, y_val_pred, average="macro", zero_division=0)), 4),
        "F1_Weighted": round(float(f1_score(y_val, y_val_pred, average="weighted", zero_division=0)), 4),
        "Test_Accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "Test_F1_Macro": round(float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
    })

raw_df = pd.DataFrame(results)

# 1. Tìm mức Accuracy và F1_Macro cao nhất trên tập Validation
max_acc = raw_df["Accuracy"].max()
max_f1 = raw_df["F1_Macro"].max()

# 2. Lọc các cấu hình đạt hiệu năng cao nhất hoặc xấp xỉ nhau (sai số <= 0.001 ~ 0.1%)
TIE_TOLERANCE = 0.001
top_candidates = raw_df[
    (raw_df["Accuracy"] >= max_acc - TIE_TOLERANCE) &
    (raw_df["F1_Macro"] >= max_f1 - TIE_TOLERANCE)
].copy()

# 3. Xử lý hòa điểm / xấp xỉ: ưu tiên Val_Loss thấp nhất, sau đó tới Accuracy và F1_Macro cao nhất
top_candidates = top_candidates.sort_values(
    by=["Val_Loss", "Accuracy", "F1_Macro"],
    ascending=[True, False, False]
)
best_row = top_candidates.iloc[0]

# Đưa mô hình tối ưu lên hàng đầu, các mô hình còn lại sắp xếp theo Accuracy, F1_Macro giảm dần và Val_Loss tăng dần
remaining_df = raw_df[raw_df["Model"] != best_row["Model"]].sort_values(
    by=["Accuracy", "F1_Macro", "Val_Loss"],
    ascending=[False, False, True]
)
results_df = pd.concat([top_candidates.iloc[[0]], remaining_df], ignore_index=True)

print("\n=== BẢNG SO SÁNH CÁC CẤU HÌNH THAM SỐ MLP (VAL & TEST SET) ===")
print(results_df.to_string(index=False))

csv_path = os.path.join(MLP_DIR, "tuning_comparison.csv")
results_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

best_cfg = next(c for c in configs if c["name"] == best_row["Model"]).copy()
best_cfg["best_epoch"] = int(best_row["Best_Epoch"])
best_cfg["val_loss"] = float(best_row["Val_Loss"])
best_cfg["val_accuracy"] = float(best_row["Accuracy"])
best_cfg["val_f1_macro"] = float(best_row["F1_Macro"])
best_cfg["test_accuracy"] = float(best_row["Test_Accuracy"])
best_cfg["test_f1_macro"] = float(best_row["Test_F1_Macro"])

json_path = os.path.join(MLP_DIR, "best_params.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(best_cfg, f, indent=4, ensure_ascii=False)

print(
    f"\nBộ tham số tối ưu nhất: {best_cfg['name']} "
    f"(Val_Acc = {best_row['Accuracy']}, Val_F1_Macro = {best_row['F1_Macro']}, Val_Loss = {best_row['Val_Loss']} | "
    f"Test_Acc = {best_row['Test_Accuracy']}, Test_F1_Macro = {best_row['Test_F1_Macro']})"
)
print(f"Đã lưu bảng so sánh tại: {csv_path}")
print(f"Đã lưu cấu hình tốt nhất tại: {json_path}")