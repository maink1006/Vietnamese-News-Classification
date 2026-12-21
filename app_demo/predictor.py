from __future__ import annotations

import os
import time
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
VEC_DIR = ROOT / "vectorization"
RESULTS_DIR = APP_DIR / "results"

# Thứ tự nhãn chuẩn (giống LabelEncoder của SVM/MLP — theo bảng chữ cái).
LABELS = [
    "Công nghệ",
    "Du lịch",
    "Giáo dục",
    "Kinh tế",
    "Pháp luật",
    "Sức khỏe",
    "Thế giới",
    "Thể thao",
]

MODEL_IDS = ["naive_bayes", "logistic_regression", "svm", "mlp"]

MODEL_INFO = {
    "naive_bayes": {
        "name": "Naive Bayes",
        "short": "NB",
        "icon": "🎲",
        "kind": "Xác suất",
        "description": "Nhanh, nhẹ, nền tảng tốt cho văn bản.",
        "detail": "MultinomialNB · alpha = 0,01",
        "color": "#F2B94B",
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "short": "LR",
        "icon": "📉",
        "kind": "Tuyến tính",
        "description": "Ổn định, dễ giải thích trọng số.",
        "detail": "LogisticRegression · C = 10",
        "color": "#5BB8FF",
    },
    "svm": {
        "name": "SVM",
        "short": "SVM",
        "icon": "✳️",
        "kind": "LinearSVC + calibration",
        "description": "Phân tách chủ đề tốt trên TF-IDF, xác suất đã hiệu chỉnh.",
        "detail": "LinearSVC (C = 1, hinge) + sigmoid CV = 5",
        "color": "#A34BFF",
    },
    "mlp": {
        "name": "MLP",
        "short": "MLP",
        "icon": "🧠",
        "kind": "Deep Learning",
        "description": "Mạng nơ-ron nhiều lớp, độ chính xác cao nhất.",
        "detail": "MLP 256–128 · dropout 0,5 · softmax",
        "color": "#40D99A",
    },
}

_CLASS_ICONS = {
    "Kinh tế": "📈",
    "Thế giới": "🌍",
    "Thể thao": "🏆",
    "Pháp luật": "⚖️",
    "Giáo dục": "🎓",
    "Sức khỏe": "❤️",
    "Công nghệ": "💻",
    "Du lịch": "🧳",
}


def class_icon(label: str) -> str:
    return _CLASS_ICONS.get(label, "📰")


def class_label(label: str) -> str:
    """Nhãn hiển thị có icon."""
    return f"{class_icon(label)} {label}"


# ----------------------------------------------------------------------
# Nạp artifact
# ----------------------------------------------------------------------
def _safe_load(path):
    """joblib.load, bỏ qua cảnh báo chênh lệch version sklearn (vô hại)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        return joblib.load(path)


def _resolve_artifact(*candidates: Path) -> Path:
    """Trả về artifact đầu tiên tồn tại.

    Sau refactor cấu trúc project, các model được chuyển vào thư mục
    `artifacts/`. Giữ thêm đường dẫn cũ để app vẫn chạy với bản checkout cũ.
    """
    for candidate in candidates:
        if candidate.exists():
            return candidate
    tried = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Không tìm thấy model artifact. Đã thử:\n" + tried
    )


@lru_cache(maxsize=1)
def load_vectorizer():
    return _safe_load(VEC_DIR / "tfidf_vectorizer.pkl")


@lru_cache(maxsize=1)
def load_svm_label_encoder():
    return _safe_load(
        _resolve_artifact(
            ROOT / "svm" / "artifacts" / "svm_label_encoder.pkl",
            ROOT / "svm" / "svm_label_encoder.pkl",
        )
    )


@lru_cache(maxsize=1)
def load_mlp_label_encoder():
    return _safe_load(
        _resolve_artifact(
            ROOT / "deeplearning" / "artifacts" / "label_encoder.pkl",
            ROOT / "deeplearning" / "label_encoder.pkl",
        )
    )


@lru_cache(maxsize=4)
def load_model(model_id: str):
    """Nạp model theo id. MLP được nạp lazy để không bắt TensorFlow lúc import."""
    if model_id == "naive_bayes":
        return _safe_load(
            _resolve_artifact(
                ROOT / "naivebayes" / "artifacts" / "naive_bayes_model.pkl",
                ROOT / "naivebayes" / "naive_bayes_model.pkl",
            )
        )
    if model_id == "logistic_regression":
        return _safe_load(ROOT / "Logistic_Regression" / "logistic_regression_model.pkl")
    if model_id == "svm":
        return _safe_load(ROOT / "svm" / "svm_calibrated_classifier.pkl")
    if model_id == "mlp":
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        return tf.keras.models.load_model(
            _resolve_artifact(
                ROOT / "deeplearning" / "artifacts" / "best_mlp_model.keras",
                ROOT / "deeplearning" / "best_mlp_model.keras",
            )
        )
    raise ValueError(f"model_id không hợp lệ: {model_id}")


def preload_all_models() -> None:
    """Gọi để nạp trước cả 4 model (app dùng khi mở trang so sánh)."""
    for model_id in MODEL_IDS:
        load_model(model_id)


# ----------------------------------------------------------------------
# Suy luận
# ----------------------------------------------------------------------
def vectorize(processed_texts) -> object:
    """Đưa (danh sách) chuỗi đã tiền xử lý qua TF-IDF đã fit trên train."""
    if isinstance(processed_texts, str):
        processed_texts = [processed_texts]
    return load_vectorizer().transform(list(processed_texts))


def _align_probabilities(proba: np.ndarray, classes) -> np.ndarray:
    """Sắp xếp cột xác suất theo đúng thứ tự LABELS."""
    classes = [str(c) for c in classes]
    missing = set(LABELS) - set(classes)
    if missing:
        raise ValueError(f"Thiếu lớp trong model: {sorted(missing)}")
    order = [classes.index(label) for label in LABELS]
    return np.asarray(proba, dtype=np.float64)[:, order]


def predict_proba_matrix(model_id: str, X) -> np.ndarray:
    """Trả mảng xác suất (n, 8) theo thứ tự LABELS."""
    model = load_model(model_id)

    if model_id == "naive_bayes":
        proba = model.predict_proba(X)
        return _align_probabilities(proba, model.classes_)

    if model_id == "logistic_regression":
        proba = model.predict_proba(X)
        return _align_probabilities(proba, model.classes_)

    if model_id == "svm":
        proba = model.predict_proba(X)
        le = load_svm_label_encoder()
        classes = le.inverse_transform(np.asarray(model.classes_).astype(int))
        return _align_probabilities(proba, classes)

    if model_id == "mlp":
        if issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        proba = model.predict(X, verbose=0)
        le = load_mlp_label_encoder()
        return _align_probabilities(proba, le.classes_)

    raise ValueError(f"model_id không hợp lệ: {model_id}")


def predict_one(model_id: str, processed_text: str) -> dict:
    """Dự đoán một văn bản đã tiền xử lý; trả label, confidence, probabilities."""
    load_model(model_id)  # không tính thời gian nạp model
    t_vector = time.perf_counter()
    X = vectorize([processed_text])
    vectorize_ms = (time.perf_counter() - t_vector) * 1000.0
    t0 = time.perf_counter()
    proba = predict_proba_matrix(model_id, X)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    proba = proba[0]
    idx = int(np.argmax(proba))
    return {
        "model_id": model_id,
        "model_name": MODEL_INFO[model_id]["name"],
        "label": LABELS[idx],
        "confidence": float(proba[idx]),
        "probabilities": proba,
        "vectorize_ms": vectorize_ms,
        "inference_ms": elapsed_ms,
    }


def predict_all(processed_text: str) -> list[dict]:
    """Dự đoán bằng cả 4 model; trả list kết quả theo MODEL_IDS."""
    t_vector = time.perf_counter()
    X = vectorize([processed_text])
    vectorize_ms = (time.perf_counter() - t_vector) * 1000.0
    results = []
    for model_id in MODEL_IDS:
        load_model(model_id)
        t0 = time.perf_counter()
        proba = predict_proba_matrix(model_id, X)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        idx = int(np.argmax(proba))
        results.append(
            {
                "model_id": model_id,
                "model_name": MODEL_INFO[model_id]["name"],
                "label": LABELS[idx],
                "confidence": float(proba[idx]),
                "probabilities": proba,
                "vectorize_ms": vectorize_ms,
                "inference_ms": elapsed_ms,
            }
        )
    return results


def _term_list(names, contributions, k=8):
    """Top token có đóng góp dương / âm, sắp xếp theo mức ảnh hưởng."""
    positive_order = np.argsort(contributions)[::-1]
    negative_order = np.argsort(contributions)
    positive = [
        {"term": str(names[i]), "contribution": float(contributions[i])}
        for i in positive_order[:k]
        if contributions[i] > 0
    ]
    negative = [
        {"term": str(names[i]), "contribution": float(contributions[i])}
        for i in negative_order[:k]
        if contributions[i] < 0
    ]
    return positive, negative


def explain_prediction(model_id: str, processed_text: str) -> dict:
    """Giải thích tương đối vì sao model chọn nhãn dự đoán cho một văn bản.

    - Naive Bayes: chênh lệch log xác suất token giữa nhãn dự đoán và nhãn thứ 2.
    - Logistic Regression: chênh lệch hệ số (coef) giữa hai nhãn, nhân TF-IDF.
    - SVM: trung bình hệ số của 5 LinearSVC con trong bộ calibrated, nhân TF-IDF.
    - MLP: gradient × input của xác suất lớp dự đoán.

    Điểm đóng góp là giải thích tương đối theo model, không phải quan hệ nhân quả.
    """
    X = vectorize([processed_text])
    proba = predict_proba_matrix(model_id, X)[0]
    order = np.argsort(proba)[::-1]
    pred_idx, second_idx = int(order[0]), int(order[1])
    pred_label, second_label = LABELS[pred_idx], LABELS[second_idx]
    names = np.asarray(load_vectorizer().get_feature_names_out(), dtype=object)
    x_row = np.asarray(X.toarray(), dtype=np.float64).ravel()

    if model_id in ("naive_bayes", "logistic_regression"):
        model = load_model(model_id)
        classes = [str(c) for c in model.classes_]
        p = classes.index(pred_label)
        s = classes.index(second_label)
        if model_id == "naive_bayes":
            weights = model.feature_log_prob_[p] - model.feature_log_prob_[s]
            method = "Naive Bayes: chênh lệch log xác suất token giữa nhãn dự đoán và nhãn gần nhất."
        else:
            weights = model.coef_[p] - model.coef_[s]
            method = "Logistic Regression: chênh lệch hệ số giữa nhãn dự đoán và nhãn gần nhất."
        contributions = x_row * np.asarray(weights, dtype=np.float64).ravel()

    elif model_id == "svm":
        model = load_model("svm")
        le = load_svm_label_encoder()
        enc_pred = int(le.transform([pred_label])[0])
        enc_second = int(le.transform([second_label])[0])
        model_classes = list(np.asarray(model.classes_))
        p = model_classes.index(enc_pred)
        s = model_classes.index(enc_second)
        fold_coefs = np.stack(
            [cc.estimator.coef_ for cc in model.calibrated_classifiers_], axis=0
        )
        mean_coef = fold_coefs.mean(axis=0)
        weights = mean_coef[p] - mean_coef[s]
        contributions = x_row * np.asarray(weights, dtype=np.float64).ravel()
        method = "SVM: trung bình hệ số LinearSVC của 5 fold, chênh lệch nhãn dự đoán và nhãn gần nhất."

    elif model_id == "mlp":
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        model = load_model("mlp")
        dense = np.asarray(X.toarray(), dtype=np.float32)
        x_tf = tf.convert_to_tensor(dense)
        with tf.GradientTape() as tape:
            tape.watch(x_tf)
            probabilities = model(x_tf, training=False)
            # So sánh cùng một đại lượng "nhãn dự đoán − nhãn gần nhất"
            # như NB/LR/SVM để điểm đóng góp có cùng ý nghĩa giữa 4 model.
            score = probabilities[0, pred_idx] - probabilities[0, second_idx]
        gradient = tape.gradient(score, x_tf).numpy()[0]
        contributions = gradient * dense[0]
        method = "MLP: gradient × input của chênh lệch xác suất giữa nhãn dự đoán và nhãn gần nhất."

    else:
        raise ValueError(f"model_id không hợp lệ: {model_id}")

    positive, negative = _term_list(names, contributions)
    return {
        "model_id": model_id,
        "predicted_label": pred_label,
        "second_label": second_label,
        "margin": float(proba[pred_idx] - proba[second_idx]),
        "positive": positive,
        "negative": negative,
        "method": method,
    }


def top_tfidf_terms(processed_text: str, k: int = 8) -> list[dict]:
    """Các token/cụm từ có trọng số TF-IDF cao nhất trong văn bản."""
    X = vectorize([processed_text]).tocoo()
    names = load_vectorizer().get_feature_names_out()
    order = np.argsort(X.data)[::-1][:k]
    return [
        {"term": str(names[X.col[i]]), "weight": float(X.data[i])}
        for i in order
    ]


# ----------------------------------------------------------------------
# Đọc tài nguyên so sánh đã sinh bởi build_app_assets.py
# ----------------------------------------------------------------------
def load_model_metrics() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "model_metrics.csv")


def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "test_predictions.csv", encoding="utf-8-sig")


__all__ = [
    "ROOT",
    "LABELS",
    "MODEL_IDS",
    "MODEL_INFO",
    "class_icon",
    "class_label",
    "load_vectorizer",
    "load_model",
    "preload_all_models",
    "vectorize",
    "predict_proba_matrix",
    "predict_one",
    "predict_all",
    "load_model_metrics",
    "load_test_predictions",
]
