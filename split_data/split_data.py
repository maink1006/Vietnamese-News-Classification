import os
import pandas as pd
import sys
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8")
# 1. Đọc dữ liệu gốc (kiểm tra thư mục data/ của nhóm để sửa đúng tên file)
DATA_PATH = "data_preprocessed/news_dataset_preprocessed.csv"
df = pd.read_csv(DATA_PATH)

TEXT_COL = "Processed_Text"
LABEL_COL = "Label"

# 3. Chia Train / Test theo tỷ lệ 80% - 20%
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,          # Cố định seed để mọi lần chạy đều ra cùng kết quả
    stratify=df[LABEL_COL]    # Giữ nguyên tỷ lệ các chủ đề báo giữa tập train và test
)

# 4. Kiểm tra kết quả chia
print(f"\nTotal valid rows: {len(df)}")
print(f"Train set: {train_df.shape[0]} rows")
print(f"Test set:  {test_df.shape[0]} rows")
print("\nLabel distribution in Train set:")
print(train_df[LABEL_COL].value_counts())

# 5. Lưu ra file mới để dùng cho bước TF-IDF và train model
train_df.to_csv("split_data/train.csv", index=False, encoding="utf-8-sig")
test_df.to_csv("split_data/test.csv", index=False, encoding="utf-8-sig")
print("\nSaved train.csv and test.csv to data/split/ successfully!")