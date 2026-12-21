# Vietnamese-News-Classification
**Đồ án kết thúc học phần [Mã học phần]: [Tên học phần]** *Đại học Kinh tế TP. Hồ Chí Minh - Trường Công nghệ và Thiết kế UEH*
---
## Đề tài: PHÂN LOẠI TIN TỨC TIẾNG VIỆT (VIETNAMESE NEWS CLASSIFICATION)

**Đề tài:** Thu thập, kiểm định và tiền xử lý dữ liệu tin tức tiếng Việt từ 5 nguồn báo điện tử (*VnExpress, Dân Trí, Tuổi Trẻ, Thanh Niên, VietnamNet*) thuộc 8 chuyên mục (*Công nghệ, Du lịch, Giáo dục, Kinh tế, Pháp luật, Sức khỏe, Thế giới, Thể thao*). Xây dựng pipeline trích xuất đặc trưng **TF-IDF**, đồng thời huấn luyện, tinh chỉnh siêu tham số và so sánh hiệu năng giữa 4 mô hình: **Multinomial Naive Bayes**, **Logistic Regression**, **LinearSVC (SVM)** và **Multi-Layer Perceptron (MLP)**.

**Yêu cầu:** Hoàn thiện toàn bộ pipeline từ thu thập dữ liệu đến đánh giá mô hình trên tập dữ liệu chia phân tầng 70/15/15 (5.898 bài viết), lưu trữ mã nguồn, kết quả thực nghiệm và biểu đồ minh họa rõ ràng để dễ tái lập và chấm điểm.

## 1. Cấu trúc thư mục

```text
Vietnamese-News-Classification/
├── crawl/                         # Script thu thập, làm sạch & kiểm định dữ liệu (step1–step5)
├── research/                      # Script & dữ liệu thô khảo sát nguồn báo
├── data/
│   ├── step3/, step4/             # URL ứng viên, bài viết thô, checkpoint & log
│   ├── audit/                     # Kết quả kiểm tra trùng lặp, nhãn, ngày & leakage
│   └── processed/                 # news_dataset.csv
├── data_preprocessed/             # news_dataset_preprocessed.csv
├── split_data/                    # split_data.py, train.csv, val.csv, test.csv
├── vectorization/                 # tfidf.py, tfidf_vectorizer.pkl, X_*_tfidf.npz
├── notebooks/
│   ├── 01_khao_sat_nguon.ipynb ... 05_ra_soat_chat_luong.ipynb
│   ├── preprocessing_vietnamese_news.ipynb
│   └── README.md
├── EDA_data_preprocessed/         # EDA.ipynb
├── Logistic_Regression/           # Logistic Regression.ipynb, results/, figures/
├── naivebayes/                    # naive_bayes.py, results/, figures/, artifacts/
├── svm/                           # tune_svm.py, train_eval_svm.py, best_params.json, results/, figures/, artifacts/
├── deeplearning/                  # tune_mlp.py, train_eval_mlp.py, best_params.json, results/, figures/, artifacts/
├── outputs/                       # Kết quả khảo sát (step1–step2) & EDA (figures/, statistics/)
├── archive/macos_numbers/         # File .numbers gốc từ macOS (lưu trữ tham khảo)
├── vietnamese-stopwords-dash.txt  # Danh sách từ dừng tiếng Việt
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Dữ liệu

Chia phân tầng theo tỷ lệ **70 / 15 / 15** (tổng 5.898 bài báo, 8 chuyên mục):

| Tập | Số mẫu | File nhãn | Ma trận TF-IDF |
| :--- | :---: | :--- | :--- |
| Train | 4.129 | `split_data/train.csv` | `vectorization/X_train_tfidf.npz` |
| Validation | 886 | `split_data/val.csv` | `vectorization/X_val_tfidf.npz` |
| Test | 883 | `split_data/test.csv` | `vectorization/X_test_tfidf.npz` |
## 3. Cài đặt & chạy

> **Lưu ý trước khi chạy:**
> - Toàn bộ các lệnh Python bên dưới cần chạy tại **thư mục gốc** `Vietnamese-News-Classification/` (không `cd` vào từng thư mục con).
> - Khuyến nghị dùng đúng phiên bản Python mà nhóm đã kiểm thử: `[điền kết quả lệnh python --version]`.

```bash
# 1. Clone repository về máy
git clone [https://github.com/maink1006/Vietnamese-News-Classification.git](https://github.com/maink1006/Vietnamese-News-Classification.git)
cd Vietnamese-News-Classification

# 2. (Khuyến nghị) Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# (Nếu PowerShell báo lỗi ExecutionPolicy, chạy:
#  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process)
# Windows (Command Prompt - CMD):
# .venv\Scripts\activate.bat
# macOS / Linux:
# source .venv/bin/activate

# 3. Cài đặt thư viện
pip install -r requirements.txt

# 4. Chia dữ liệu & vector hóa TF-IDF (tùy chọn — repo đã có sẵn kết quả)
python split_data/split_data.py
python vectorization/tfidf.py

# 5. Huấn luyện & đánh giá các mô hình
# (tune_*.py là tùy chọn nếu chỉ muốn đánh giá lại với best_params.json có sẵn)
python naivebayes/naive_bayes.py

python svm/tune_svm.py
python svm/train_eval_svm.py

python deeplearning/tune_mlp.py
python deeplearning/train_eval_mlp.py

# Logistic Regression: chạy bằng Jupyter Notebook hoặc VS Code (chọn kernel .venv)
# File: Logistic_Regression/Logistic Regression.ipynb
```

> **Ghi chú về pipeline trước & file đầu ra:**
> - Các bước **thu thập, kiểm định, tiền xử lý và EDA** đã có sẵn dữ liệu đầu ra (`data/processed/news_dataset.csv`, `data_preprocessed/news_dataset_preprocessed.csv`). Nếu muốn xem lại quy trình, mở theo thứ tự: `notebooks/01_khao_sat_nguon.ipynb` → `05_ra_soat_chat_luong.ipynb`, `notebooks/preprocessing_vietnamese_news.ipynb`, và `EDA_data_preprocessed/EDA.ipynb`.
> - Để giữ nguyên khả năng tương thích đường dẫn trong code gốc, khi chạy lại các script mô hình, file đầu ra mới sẽ được lưu trực tiếp trong `naivebayes/`, `svm/`, `deeplearning/`, `Logistic_Regression/` .
## 4. Kết quả đánh giá (Validation & Test)

| Mô hình | Cấu hình tốt nhất | Val Accuracy | Val F1-Macro | Test Accuracy | Test F1-Macro |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive Bayes | `MultinomialNB(alpha=0.01)` | 0.9086 | 0.9068 | 0.9105 | 0.9096 |
| Logistic Regression | `LR_C10_NoWeight` (`C=10.0`, `class_weight=None`) | — | — | 0.9332 | 0.9324 |
| SVM | `LinearSVC_C1.0_hinge_none` (`C=1.0`, `loss=hinge`) | 0.9312 | 0.9300 | 0.9343 | 0.9334 |
| **MLP (Deep Learning)** | `MLP_2L_Batch32` (`[256, 128]`, dropout `0.5`, lr `0.0005`, bs `32`) | **0.9334** | **0.9317** | **0.9377** | **0.9369** |

## 5. Kết quả đạt được

* **Bộ dữ liệu sạch, cân bằng và tái lập được:** Thu thập và kiểm định **5.898 bài báo tiếng Việt** từ 5 nguồn báo thuộc 8 chuyên mục, đã xử lý trùng lặp/rò rỉ dữ liệu, tiền xử lý tiếng Việt và chia phân tầng 70/15/15 (Train 4.129, Val 886, Test 883).
* **Mô hình đạt độ chính xác cao nhất:** **MLP (`MLP_2L_Batch32`)** dẫn đầu trên tập Test với **Accuracy 93.77%** và **F1-Macro 93.69%**, nhỉnh hơn LinearSVC (93.43%), Logistic Regression (93.32%) và cao hơn rõ rệt so với Multinomial Naive Bayes (91.05%).
* **Tối ưu tốc độ với mô hình tuyến tính:** **LinearSVC** đạt kết quả sát MLP (chênh chỉ 0.34% Accuracy) nhưng cực nhẹ — huấn luyện ~**0.17 giây** và dự đoán toàn bộ tập Test ~**0.0005 giây**; phù hợp khi cần triển khai nhanh, ít tài nguyên.
* **Mã nguồn gọn gàng, dễ đánh giá:** Toàn bộ pipeline (thu thập → kiểm định → EDA → vector hóa → 4 mô hình), file mô hình, bảng số liệu và biểu đồ được sắp xếp rõ ràng, sẵn sàng chạy lại để kiểm chứng.
