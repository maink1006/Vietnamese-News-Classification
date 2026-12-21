# News Classifier — Streamlit app

Ứng dụng demo phân loại tin tức tiếng Việt thành 8 chuyên mục bằng 4 mô hình đã huấn luyện:
Naive Bayes, Logistic Regression, SVM (LinearSVC + sigmoid calibration) và MLP.

Giao diện lấy cảm hứng từ `News Classifier.html`; toàn bộ số liệu, xác suất, confusion matrix
và phân tích khác biệt là kết quả thật trên 883 bài test.

## Chạy app

```bash
cd /Users/mainguyen/Downloads/Vietnamese-News-Classification
source .venv/bin/activate
streamlit run app.py
```

Hoặc không kích hoạt venv:

```bash
.venv/bin/streamlit run app.py
```

Nếu chưa có `.venv`:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Kernel/IDE phải trỏ vào `.venv/bin/python`** (Python 3.12.16). Python 3.12 Homebrew
> của hệ thống chỉ có `numpy`, không có các thư viện app.
> `.venv/` đã được thêm vào `.gitignore` (khoảng 2 GB, không commit).

## Các file app

| File | Vai trò |
|---|---|
| `app.py` | Toàn bộ giao diện Streamlit: Dashboard, So sánh mô hình, Phân tích khác biệt, Thống kê, Lịch sử, Giới thiệu |
| `preprocessing.py` | Tách từ cell 7 của notebook; giữ nguyên pipeline cũ đã tạo `split_data` (underthesea, `_WORD`, stopwords, giữ từ phủ định) |
| `predictor.py` | Nạp vectorizer + 4 model, align xác suất theo 8 nhãn, dự đoán đơn/all |
| `build_app_assets.py` | Sinh `results/` từ model + test split: metrics, dự đoán, xác suất, thống kê bất đồng, tin mẫu |
| `results/` | Tài nguyên đã sinh sẵn cho app (metrics, test predictions, xác suất, dataset stats) |
| `assets/style.css` | Giao diện tối tím neon + vàng gold |
| `.streamlit/config.toml` | Theme dark, ẩn Deploy button |
| `requirements.txt` | Phiên bản thư viện đã kiểm thử trên Python 3.12 |

## Tính năng chính

### Dashboard
- Dán **tiêu đề + nội dung** hoặc nhập **link** từ 5 báo: VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí, VietnamNet.
- Dùng parser sẵn có `crawl/step4_parsers.py` (`parse_article`) cho link.
- Chọn 1 trong 4 mô hình, hoặc **So sánh tất cả**.
- Hiển thị nhãn dự đoán, độ tin cậy, **xác suất của cả 8 lớp** (thanh ngang sắp xếp theo xác suất).
- Khi so sánh tất cả: bảng dự đoán 4 mô hình + bảng xác suất 8 lớp × 4 mô hình + bỏ phiếu đa số.
- 4 tin mẫu thật từ tập test được chọn sẵn để bấm thử; link nhập có thể lỗi mạng → vẫn có thể dán nội dung.

### So sánh mô hình (`883` bài test)
1. **Accuracy, Precision, Recall, F1** (macro; kèm F1 weighted, log loss) — bảng có highlight giá trị tốt nhất.
2. Grouped bar chart 4 chỉ số cho 4 mô hình.
3. **Thời gian suy luận** trên cùng 883 bài (median 5 lần, 1 warm-up; không gồm tiền xử lý/TF-IDF).
4. **Confusion matrix** cho từng mô hình — 8×8, số bài + tỷ lệ theo hàng; kèm top cặp nhầm lẫn.
5. F1 từng lớp cho 4 mô hình; bảng per-class chi tiết; tải `model_metrics.csv`.

### Phân tích khác biệt
- 67/883 ca bất đồng (7,59%); 785 ca cả 4 mô hình đều đúng; 36 ca cả 4 đều sai.
- Phân bố số mô hình đúng, tỷ lệ đồng thuận từng cặp, nhãn nào gây bất đồng nhiều nhất.
- Bảng 67 ca bất đồng, lọc theo nhãn thật.
- Chọn một ca để xem: dự đoán + độ tin cậy từng mô hình, **xác suất 8 lớp × 4 mô hình**, nội dung trích, giải thích vì sao các mô hình có thể khác nhau.

### Thống kê dữ liệu
- 5.898 bài, 8 chủ đề, 5 nguồn, 10.000 đặc trưng TF-IDF.
- Phân chia canonical: 4.129 train / 886 validation / 883 test.
- Phân bố nhãn, phân bố nguồn báo, token/bài trung bình.
- Từ khóa đặc trưng theo nhãn (chi-square).

### Lịch sử
- Lưu các lượt phân loại trong **phiên hiện tại** (`st.session_state`), tìm kiếm/lọc theo nhãn & mô hình, tải CSV, xóa lịch sử phiên.
- Khi chọn "So sánh tất cả", lịch sử ghi 4 dòng (mỗi mô hình một dòng).

## Sinh lại tài nguyên (khi đổi model hoặc dữ liệu test)

```bash
source .venv/bin/activate
python build_app_assets.py
```

Script đọc:
- `split_data/test.csv` + `vectorization/X_test_tfidf.npz`
- 4 model trong `naivebayes/`, `Logistic_Regression/`, `svm/`, `deeplearning/`
- `data/audit/news_dataset_reviewed.csv` (Title/Content/Source cho ví dụ)
- `data_preprocessed/news_dataset_preprocessed.csv` (thống kê token)

Sau khi chạy, `results/` được cập nhật và app đọc lại (cache `st.cache_data`; refresh trang nếu cần).

## Lưu ý
- SVM trong app dùng `svm/svm_calibrated_classifier.pkl` + `svm_label_encoder.pkl` (không dùng bản LinearSVC gốc không có xác suất).
- MLP cần TensorFlow; lần đầu dự đoán sẽ nạp model (chậm hơn vài giây).
- Cảnh báo `InconsistentVersionWarning` của sklearn khi load vectorizer/NB/label encoder được bỏ qua trong `predictor.py`; dự đoán đã kiểm tra khớp métric (MLP 93,77%; SVM 93,66%; LR 93,32%; NB 91,05%).
- Lịch sử chỉ trong phiên; tải lại trang sẽ mất.

## Ảnh giao diện (chụp từ app đang chạy)

| Dashboard | So sánh mô hình |
|---|---|
| ![Dashboard](screenshots/app_dashboard.png) | ![So sánh mô hình](screenshots/app_compare.png) |

| Phân tích khác biệt | Thời gian suy luận |
|---|---|
| ![Phân tích khác biệt](screenshots/app_disagreement.png) | ![Thời gian suy luận](screenshots/app_inference_time.png) |
