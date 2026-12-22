# Vietnamese-News-Classification
**Đồ án kết thúc học phần 26C1INF50907602: Xử lý ngôn ngữ tự nhiên** *Đại học Kinh tế TP. Hồ Chí Minh - Trường Công nghệ và Thiết kế UEH*
Nhóm sinh viên:
- Quách Quỳnh Thục Nghi
- Nguyễn Kim Mai
- Nguyễn Kiều Vi
- Trịnh Kim Chi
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
├── app_demo/                      # Streamlit app: app.py, predictor.py, preprocessing.py, assets/, results/, screenshots/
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
> - Các lệnh pipeline bên dưới chạy tại **thư mục gốc** `Vietnamese-News-Classification/` (không `cd` vào từng thư mục con). Riêng app Streamlit chạy trong `app_demo/` — xem mục 6.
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



## 5. Kết quả đạt được

* **Bộ dữ liệu sạch, cân bằng và tái lập được:** Thu thập và kiểm định **5.898 bài báo tiếng Việt** từ 5 nguồn báo thuộc 8 chuyên mục, đã xử lý trùng lặp/rò rỉ dữ liệu, tiền xử lý tiếng Việt và chia phân tầng 70/15/15 (Train 4.129, Val 886, Test 883).
* **Mô hình đạt độ chính xác cao nhất:** **MLP (`MLP_2L_Batch32`)** dẫn đầu trên tập Test với **Accuracy 93.77%** và **F1-Macro 93.69%**, nhỉnh hơn LinearSVC (93.43%), Logistic Regression (93.32%) và cao hơn rõ rệt so với Multinomial Naive Bayes (91.05%).
* **Tối ưu tốc độ với mô hình tuyến tính:** **LinearSVC** đạt kết quả sát MLP (chênh chỉ 0.34% Accuracy) nhưng cực nhẹ — huấn luyện ~**0.17 giây** và dự đoán toàn bộ tập Test ~**0.0005 giây**; phù hợp khi cần triển khai nhanh, ít tài nguyên.
* **Mã nguồn gọn gàng, dễ đánh giá:** Toàn bộ pipeline (thu thập → kiểm định → EDA → vector hóa → 4 mô hình), file mô hình, bảng số liệu và biểu đồ được sắp xếp rõ ràng, sẵn sàng chạy lại để kiểm chứng.

## 6. Ứng dụng demo Streamlit (app_demo)

Ứng dụng demo phân loại tin tức tiếng Việt thành 8 chuyên mục bằng 4 mô hình đã huấn luyện:
Naive Bayes, Logistic Regression, SVM (LinearSVC + sigmoid calibration) và MLP.

Điểm nhấn: sau khi nhập văn bản/link, app không chỉ trả nhãn mà còn **giải thích dựa vào
chính bài vừa nhập** — xác suất 8 lớp, token ảnh hưởng, highlight trên văn bản gốc,
thống kê đầu vào và so sánh các mô hình trên cùng bài đó. Các phân tích của toàn bộ
5.898 bài được gom vào tab **Giới thiệu**.

### 6.1. Chạy app

Chạy từ **thư mục gốc** repo, sau đó vào `app_demo/` (để Streamlit đọc `app_demo/.streamlit/config.toml`):

```bash
source .venv/bin/activate
cd app_demo
streamlit run app.py
```

Hoặc không kích hoạt venv, từ thư mục gốc:

```bash
cd app_demo && ../.venv/bin/streamlit run app.py
```

Nếu chưa có `.venv`, tạo ở thư mục gốc repo:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Kernel/IDE phải trỏ vào `.venv/bin/python`** (Python 3.12.16). Python 3.12 Homebrew
> hệ thống chỉ có `numpy`; `.venv/` đã nằm trong `.gitignore` (không commit).

### 6.2. Cấu trúc giao diện

Sidebar chỉ còn 3 mục: **Phân loại**, **Lịch sử**, **Giới thiệu**.

#### Phân loại — phân tích gắn với bài đang nhập

1. Nhập tiêu đề + nội dung (hoặc link) → chọn mô hình → **Phân tích**.
2. **8 tin mẫu** (đủ 8 chủ đề) và **5 link mẫu** (mỗi báo 1 link); mẫu có nhãn gốc để đối chiếu.
3. Kết quả:
   - Nhãn dự đoán, confidence, top-1/top-2 gap, entropy. Cảnh báo khi confidence < 55%
     hoặc entropy > 0,65; cảnh báo với văn bản quá ngắn / không có dấu tiếng Việt.
   - **Xác suất 8 lớp** dạng thanh ngang + badge SVG theo chuyên mục.
   - **Token ảnh hưởng đến dự đoán** (top ủng hộ / kéo xuống):
     - Naive Bayes: chênh lệch log xác suất token.
     - LR/SVM: chênh lệch hệ số nhân TF-IDF (SVM trung bình 5 fold LinearSVC).
     - MLP: gradient × input của **chênh lệch xác suất nhãn dự đoán − nhãn gần nhất**
       (cùng ý nghĩa với NB/LR/SVM).
   - **Highlight xanh/đỏ trực tiếp trên văn bản gốc** và bảng top token TF-IDF.
   - **Thời gian tách riêng**: tải trang (nếu link) · tiền xử lý · vector hóa TF-IDF · suy luận model.
   - Với “So sánh tất cả”: bảng nhãn/độ tin cậy/thời gian, bảng 8 lớp × 4 model, bỏ phiếu đa số,
     và chọn model để xem giải thích + highlight.
4. Đổi model/văn bản sau khi đã phân tích → banner nhắc kết quả đang cũ, bấm Phân tích lại.
5. Khi chọn tin mẫu: giữ `true_label` để hiện badge **✓ Đúng nhãn gốc / ✗ Sai nhãn gốc**;
   edit văn bản sẽ reset nhãn gốc. Sau khi bấm Phân tích, trang tự cuộn xuống kết quả.

#### Giới thiệu — 4 tab con

- **Tổng quan**: bài toán, pipeline, 4 model, lưu ý sử dụng.
- **Thống kê dữ liệu**: 5.898 bài, 8 nhãn, 5 nguồn; split 4.129/886/883; phân bố nhãn/nguồn
  (dùng chung thang 0–100% tổng số bài); top token chi-square đã bỏ dấu `_`.
- **So sánh mô hình**: Accuracy/Precision/Recall/F1 (macro & weighted), log loss; biểu đồ
  cột trục 0–100% có nhãn số, không cắt trục; thời gian suy luận; confusion matrix từng model;
  F1 từng lớp.
- **Phân tích khác biệt**: 67/883 ca bất đồng; bảng ca bất đồng tô xanh/đỏ theo đúng/sai,
  chọn checkbox ở đầu dòng để xem chi tiết; xác suất 8 lớp của 4 model.
  Câu về cặp nhầm lẫn được tính động từ dữ liệu, không hard-code.

#### Lịch sử

- 4 thẻ nhanh: số lượt phân tích, chủ đề phổ biến, độ tin cậy trung bình, số chủ đề đã gặp.
- Có `batch_id` để gom 4 dòng của cùng một lần “So sánh tất cả” và cột “Nhóm” đồng thuận.
- Bấm chọn lần phân tích → **Xem lại chi tiết** (mở lại đúng input, model, kết quả, nhãn gốc).
- Tìm kiếm/lọc theo nhãn & model; **CSV tải về là bảng đang lọc**; xóa lịch sử phiên.

### 6.3. File app

| File | Vai trò |
|---|---|
| `app_demo/app.py` | Toàn bộ giao diện: Phân loại · Lịch sử · Giới thiệu (4 tab) |
| `app_demo/preprocessing.py` | Tách từ cell 7 notebook; pipeline cũ tạo `split_data` |
| `app_demo/predictor.py` | Nạp model, dự đoán, xác suất, explain (`explain_prediction`), top TF-IDF |
| `app_demo/build_app_assets.py` | Sinh metrics, test predictions, xác suất, sample articles + link samples |
| `app_demo/results/` | model_metrics, per_class_metrics, test_predictions, probabilities, samples... |
| `app_demo/assets/style.css` | Giao diện tối tím neon + vàng gold, badge SVG, highlight token |
| `app_demo/.streamlit/config.toml` | Theme dark |
| `requirements.txt` | Thư viện cho pipeline và app (đã gồm Streamlit + Altair) |

### 6.4. Sinh lại tài nguyên

```bash
source .venv/bin/activate
cd app_demo
python build_app_assets.py
```

Script đọc `split_data/test.csv` + `vectorization/X_test_tfidf.npz`, 4 model (các thư mục
`artifacts/` sau refactor), `data/audit/news_dataset_reviewed.csv` và
`data_preprocessed/news_dataset_preprocessed.csv`. Sau đó cập nhật `app_demo/results/` gồm cả
`sample_articles.json` (8 mẫu) và `sample_links.json` (5 link mẫu).

### 6.5. Lưu ý

- SVM dùng `svm/svm_calibrated_classifier.pkl` + `svm/artifacts/svm_label_encoder.pkl`.
- MLP cần TensorFlow; lần đầu nạp model sẽ chậm hơn.
- Điểm đóng góp token là **giải thích tương đối theo model**, không phải quan hệ nhân quả.
- Lịch sử chỉ trong phiên; tải lại trang sẽ mất.
- Chưa có upload CSV/TXT để phân loại hàng loạt (batch) — là hướng mở rộng nếu cần.
- `app_demo/reference/News Classifier.html` là bản mockup giao diện tham khảo ban đầu.

### 6.6. Ảnh giao diện

| Phân loại | Kết quả + giải thích + highlight |
|---|---|
| ![Phân loại](app_demo/screenshots/app_dashboard.png) | ![Kết quả và giải thích](app_demo/screenshots/app_explanation.png) |

| So sánh mô hình | Thời gian suy luận |
|---|---|
| ![So sánh mô hình](app_demo/screenshots/app_compare.png) | ![Thời gian suy luận](app_demo/screenshots/app_inference_time.png) |

| Phân tích khác biệt | Thống kê dữ liệu |
|---|---|
| ![Phân tích khác biệt](app_demo/screenshots/app_disagreement.png) | ![Thống kê dữ liệu](app_demo/screenshots/app_about_stats.png) |

