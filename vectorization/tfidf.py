import os
import sys
import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

sys.stdout.reconfigure(encoding="utf-8")

# Xác định thư mục hiện tại (vectorization/) và thư mục chứa dữ liệu chia (split_data/)
VEC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(VEC_DIR)
SPLIT_DIR = os.path.join(ROOT_DIR, "split_data")

# 1. Đọc dữ liệu train và test từ thư mục split_data/
train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))

TEXT_COL = "Processed_Text"

# Tránh lỗi NaN nếu có ô văn bản trống khi đọc từ CSV
X_train_text = train_df[TEXT_COL].astype(str)
X_test_text = test_df[TEXT_COL].astype(str)
X_val_text = val_df[TEXT_COL].astype(str)

# 2. Vector hóa bằng TF-IDF (chỉ fit trên tập Train để tránh rò rỉ dữ liệu)
tfidf = TfidfVectorizer(
    max_features=10000,   # Giữ tối đa 10.000 đặc trưng quan trọng nhất
    ngram_range=(1, 2),   # Lấy từ đơn (unigram) và cụm 2 từ (bigram)
    min_df=2              # Bỏ qua từ xuất hiện ít hơn 2 lần
)

X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)
X_val_tfidf = tfidf.transform(X_val_text)

# 3. Lưu ra các file ngay trong thư mục vectorization/
joblib.dump(tfidf, os.path.join(VEC_DIR, "tfidf_vectorizer.pkl"))
save_npz(os.path.join(VEC_DIR, "X_train_tfidf.npz"), X_train_tfidf)
save_npz(os.path.join(VEC_DIR, "X_test_tfidf.npz"), X_test_tfidf)
save_npz(os.path.join(VEC_DIR, "X_val_tfidf.npz"), X_val_tfidf)

print("TF-IDF vectorization completed!")
print("X_train_tfidf shape:", X_train_tfidf.shape)
print("X_test_tfidf shape: ", X_test_tfidf.shape)
print("X_val_tfidf shape: ", X_val_tfidf.shape)
print("Saved files to:", VEC_DIR)