# News Classifier — Streamlit app

Ứng dụng demo phân loại tin tức tiếng Việt thành 8 chuyên mục bằng 4 mô hình đã huấn luyện:
Naive Bayes, Logistic Regression, SVM (LinearSVC + sigmoid calibration) và MLP.

Điểm nhấn: sau khi nhập văn bản/link, app không chỉ trả nhãn mà còn **giải thích dựa vào
chính bài vừa nhập** — xác suất 8 lớp, token ảnh hưởng, highlight trên văn bản gốc,
thống kê đầu vào và so sánh các mô hình trên cùng bài đó. Các phân tích của toàn bộ
5.898 bài được gom vào tab **Giới thiệu**.

## Chạy app

```bash
cd /Users/mainguyen/Downloads/Vietnamese-News-Classification
source .venv/bin/activate
streamlit run app.py
```

Hoặc không kích hoạt venv: `.venv/bin/streamlit run app.py`.

Nếu chưa có `.venv`:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Kernel/IDE phải trỏ vào `.venv/bin/python`** (Python 3.12.16). Python 3.12 Homebrew
> hệ thống chỉ có `numpy`; `.venv/` đã nằm trong `.gitignore` (không commit).

## Cấu trúc giao diện

Sidebar chỉ còn 3 mục: **Phân loại**, **Lịch sử**, **Giới thiệu**.

### Phân loại — phân tích gắn với bài đang nhập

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

### Giới thiệu — 4 tab con

- **Tổng quan**: bài toán, pipeline, 4 model, lưu ý sử dụng.
- **Thống kê dữ liệu**: 5.898 bài, 8 nhãn, 5 nguồn; split 4.129/886/883; phân bố nhãn/nguồn
  (dùng chung thang 0–100% tổng số bài); top token chi-square đã bỏ dấu `_`.
- **So sánh mô hình**: Accuracy/Precision/Recall/F1 (macro & weighted), log loss; biểu đồ
  cột trục 0–100% có nhãn số, không cắt trục; thời gian suy luận; confusion matrix từng model;
  F1 từng lớp.
- **Phân tích khác biệt**: 67/883 ca bất đồng; bảng ca bất đồng tô xanh/đỏ theo đúng/sai,
  chọn checkbox ở đầu dòng để xem chi tiết; xác suất 8 lớp của 4 model.
  Câu về cặp nhầm lẫn được tính động từ dữ liệu, không hard-code.

### Lịch sử

- 4 thẻ nhanh: số lượt phân tích, chủ đề phổ biến, độ tin cậy trung bình, số chủ đề đã gặp.
- Có `batch_id` để gom 4 dòng của cùng một lần “So sánh tất cả” và cột “Nhóm” đồng thuận.
- Bấm chọn lần phân tích → **Xem lại chi tiết** (mở lại đúng input, model, kết quả, nhãn gốc).
- Tìm kiếm/lọc theo nhãn & model; **CSV tải về là bảng đang lọc**; xóa lịch sử phiên.

## File app

| File | Vai trò |
|---|---|
| `app.py` | Toàn bộ giao diện: Phân loại · Lịch sử · Giới thiệu (4 tab) |
| `preprocessing.py` | Tách từ cell 7 notebook; pipeline cũ tạo `split_data` |
| `predictor.py` | Nạp model, dự đoán, xác suất, explain (`explain_prediction`), top TF-IDF |
| `build_app_assets.py` | Sinh metrics, test predictions, xác suất, sample articles + link samples |
| `results/` | model_metrics, per_class_metrics, test_predictions, probabilities, samples... |
| `assets/style.css` | Giao diện tối tím neon + vàng gold, badge SVG, highlight token |
| `.streamlit/config.toml` | Theme dark |
| `requirements.txt` | Thư viện cho pipeline và app (đã gồm Streamlit + Altair) |

## Sinh lại tài nguyên

```bash
source .venv/bin/activate
python build_app_assets.py
```

Script đọc `split_data/test.csv` + `vectorization/X_test_tfidf.npz`, 4 model (các thư mục
`artifacts/` sau refactor), `data/audit/news_dataset_reviewed.csv` và
`data_preprocessed/news_dataset_preprocessed.csv`. Sau đó cập nhật `results/` gồm cả
`sample_articles.json` (8 mẫu) và `sample_links.json` (5 link mẫu).

## Lưu ý

- SVM dùng `svm/svm_calibrated_classifier.pkl` + `svm/artifacts/svm_label_encoder.pkl`.
- MLP cần TensorFlow; lần đầu nạp model sẽ chậm hơn.
- Điểm đóng góp token là **giải thích tương đối theo model**, không phải quan hệ nhân quả.
- Lịch sử chỉ trong phiên; tải lại trang sẽ mất.
- Chưa có upload CSV/TXT để phân loại hàng loạt (batch) — là hướng mở rộng nếu cần.

## Ảnh giao diện

| Phân loại | Kết quả + giải thích + highlight |
|---|---|
| ![Phân loại](screenshots/app_dashboard.png) | ![Kết quả và giải thích](screenshots/app_explanation.png) |

| So sánh mô hình | Thời gian suy luận |
|---|---|
| ![So sánh mô hình](screenshots/app_compare.png) | ![Thời gian suy luận](screenshots/app_inference_time.png) |

| Phân tích khác biệt | Thống kê dữ liệu |
|---|---|
| ![Phân tích khác biệt](screenshots/app_disagreement.png) | ![Thống kê dữ liệu](screenshots/app_about_stats.png) |
