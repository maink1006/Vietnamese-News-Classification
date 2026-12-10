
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
# 1. XÁC ĐỊNH ĐƯỜNG DẪN

DL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(DL_DIR)

SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")
VEC_DIR = os.path.join(ROOT_DIR, "vectorization")
MODEL_DIR = os.path.join(ROOT_DIR, "naivebayes")
RESULT_DIR = os.path.join(ROOT_DIR, "naivebayes")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 2. ĐỌC DỮ LIỆU


test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))

y_train = train_df["Label"]
y_test = test_df["Label"]
y_val = val_df["Label"]

X_train = load_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz")).astype(np.float32)
X_test = load_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz")).astype(np.float32)
X_val = load_npz(os.path.join(VEC_DIR, "X_val_tfidf.npz")).astype(np.float32)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("X_val:", X_val.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
print("y_val:", y_val.shape)

assert X_train.shape[0] == len(y_train)
assert X_test.shape[0] == len(y_test)
assert X_val.shape[0] == len(y_val)
assert X_train.shape[1] == X_test.shape[1]
assert X_train.shape[1] == X_val.shape[1]

# 3. KHỞI TẠO VÀ HUẤN LUYỆN NAIVE BAYES

nb_model = MultinomialNB(alpha=1.0)

start_train = time.perf_counter()

nb_model.fit(X_train, y_train)

train_time = time.perf_counter() - start_train

# 4. DỰ ĐOÁN VÀ TÍNH THỜI GIAN INFERENCE

start_infer = time.perf_counter()

y_pred = nb_model.predict(X_test)

infer_time = time.perf_counter() - start_infer

# Xác suất dự đoán để tính Log Loss
y_prob = nb_model.predict_proba(X_test)

# 5. TÍNH CÁC CHỈ SỐ ĐÁNH GIÁ

acc = accuracy_score(y_test, y_pred)

prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)

rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)

f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

prec_weighted = precision_score( y_test, y_pred, average="weighted", zero_division=0)

rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)

f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

test_loss = log_loss(y_test, y_prob, labels=nb_model.classes_)

train_prob = nb_model.predict_proba(X_train)

train_loss = log_loss(y_train, train_prob, labels=nb_model.classes_)

# 6. LƯU BẢNG TỔNG HỢP METRICS

metrics_result = {
 "Model": "Multinomial Naive Bayes",
 "Architecture": "MultinomialNB(alpha=1.0)",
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

print("\nMODEL EVALUATION")
print(metrics_df.T.to_string(header=False))

metrics_df.to_csv(os.path.join(RESULT_DIR, "naive_bayes_metrics.csv"),index=False)

# 7. CLASSIFICATION REPORT THEO TỪNG DANH MỤC

report = classification_report(y_test,y_pred,output_dict=True,zero_division=0)

report_df = pd.DataFrame(report).T

print("\n CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

report_df.to_csv(os.path.join(RESULT_DIR, "naive_bayes_classification_report.csv"),index=True)

# 8. CONFUSION MATRIX
labels = nb_model.classes_

cm = confusion_matrix(y_test, y_pred, labels=labels)

cm_df = pd.DataFrame(cm, index=labels, columns=labels)

cm_df.to_csv(os.path.join(RESULT_DIR, "naive_bayes_confusion_matrix.csv"))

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
        plt.text(j, i, format(cm[i, j], "d"),ha="center",va="center",color="white" if cm[i, j] > threshold else "black")

plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()

plt.savefig(os.path.join(RESULT_DIR, "naive_bayes_confusion_matrix.png"),dpi=300,bbox_inches="tight")

plt.show()

# 9. LEARNING CURVE: ACCURACY VÀ LOG LOSS

fractions = [0.2, 0.4, 0.6, 0.8, 1.0]

train_sizes = []
train_accuracies = []
test_accuracies = []
train_losses = []
test_losses = []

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
    indices, _ = train_test_split(np.arange(len(y_train)),train_size=n_samples,stratify=y_train,random_state=42)

 X_subset = X_train[indices]
 y_subset = y_train.iloc[indices]

 temp_model = MultinomialNB(alpha=1.0)
 temp_model.fit(X_subset, y_subset)

 # Accuracy
 train_pred = temp_model.predict(X_subset)
 test_pred = temp_model.predict(X_test)
 train_acc = accuracy_score(y_subset, train_pred)
 test_acc = accuracy_score(y_test, test_pred)
 # Log Loss
 train_prob = temp_model.predict_proba(X_subset)
 test_prob = temp_model.predict_proba(X_test)

 train_logloss = log_loss(y_subset, train_prob, labels=classes)
 test_logloss = log_loss(y_test, test_prob, labels=classes)

 train_sizes.append(n_samples)
 train_accuracies.append(train_acc)
 test_accuracies.append(test_acc)
 train_losses.append(train_logloss)
 test_losses.append(test_logloss)

# 10. VẼ BIỂU ĐỒ ACCURACY VÀ LOSS=

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(train_sizes, train_accuracies,marker="o", label="Train Accuracy")

axes[0].plot(train_sizes, test_accuracies,marker="o", label="Test Accuracy")

axes[0].set_title("Learning Curve - Accuracy")
axes[0].set_xlabel("Number of Training Samples")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Log Loss
axes[1].plot(train_sizes, train_losses,marker="o", label="Train Log Loss")

axes[1].plot(train_sizes, test_losses,marker="o", label="Test Log Loss")

axes[1].set_title("Learning Curve - Log Loss")
axes[1].set_xlabel("Number of Training Samples")
axes[1].set_ylabel("Log Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(os.path.join(RESULT_DIR, "naive_bayes_learning_curve.png"),dpi=300,bbox_inches="tight")

plt.show()

# 11. LƯU MÔ HÌNH

model_path = os.path.join(
 MODEL_DIR, "naive_bayes_model.pkl"
)

joblib.dump(nb_model, model_path)

print("\nModel saved successfully!")
print("Model path:", model_path)
print("Results path:", RESULT_DIR)

