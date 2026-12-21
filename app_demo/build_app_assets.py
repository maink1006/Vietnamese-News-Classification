from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

import predictor

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
RES = APP_DIR / "results"
RES.mkdir(exist_ok=True)

MODEL_IDS = predictor.MODEL_IDS
LABELS = predictor.LABELS


def eval_metrics(y_true, y_pred, proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "log_loss": log_loss(y_true, proba, labels=LABELS),
    }


def benchmark_model(model_id, X_test, repeats=5):
    """Thời gian suy luận model (median) trên toàn bộ 883 bài test."""
    predictor.load_model(model_id)
    # warm-up
    predictor.predict_proba_matrix(model_id, X_test)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predictor.predict_proba_matrix(model_id, X_test)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    test = pd.read_csv(ROOT / "split_data" / "test.csv", encoding="utf-8-sig")
    y_true = test["Label"].astype(str).values
    X_test = load_npz(ROOT / "vectorization" / "X_test_tfidf.npz")
    assert X_test.shape[0] == len(test), (X_test.shape, len(test))

    audit = pd.read_csv(
        ROOT / "data" / "audit" / "news_dataset_reviewed.csv",
        encoding="utf-8-sig",
        usecols=["ID", "Title", "Content", "Source", "Label", "Split", "URL"],
    )
    meta = test[["ID"]].merge(audit, on="ID", how="left", validate="one_to_one")
    assert meta["Title"].notna().all(), "Thiếu Title cho một số bài test"
    assert meta["Content"].notna().all(), "Thiếu Content cho một số bài test"

    # Thống kê dữ liệu cho trang Thống kê
    pre = pd.read_csv(
        ROOT / "data_preprocessed" / "news_dataset_preprocessed.csv",
        encoding="utf-8-sig",
        usecols=["ID", "Label", "Split", "Processed_Text"],
    )
    token_counts = pre["Processed_Text"].str.split().str.len()
    dataset_stats = {
        "n_articles": int(len(audit)),
        "n_labels": int(audit["Label"].nunique()),
        "n_features": 10000,
        "n_sources": int(audit["Source"].nunique()),
        "label_counts": {
            str(k): int(v) for k, v in audit["Label"].value_counts().items()
        },
        "split_counts": {str(k): int(v) for k, v in pre["Split"].value_counts().items()},
        "source_counts": {
            str(k): int(v) for k, v in audit["Source"].value_counts().items()
        },
        "mean_tokens": round(float(token_counts.mean()), 2),
        "median_tokens": round(float(token_counts.median()), 2),
        "min_tokens": int(token_counts.min()),
        "max_tokens": int(token_counts.max()),
    }
    (RES / "dataset_stats.json").write_text(
        json.dumps(dataset_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metrics_rows = []
    per_class_rows = []
    probas = {}
    predictions = {}
    for model_id in MODEL_IDS:
        info = predictor.MODEL_INFO[model_id]
        print(f"Đang chạy {info['name']} ...", flush=True)
        proba = predictor.predict_proba_matrix(model_id, X_test)
        assert proba.shape == (len(test), len(LABELS)), proba.shape
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        y_pred = np.array(LABELS)[proba.argmax(axis=1)]
        m = eval_metrics(y_true, y_pred, proba)

        elapsed = benchmark_model(model_id, X_test, repeats=5)
        m.update(
            {
                "model_id": model_id,
                "model_name": info["name"],
                "inference_ms_test": round(elapsed * 1000.0, 3),
                "inference_ms_per_article": round(elapsed * 1000.0 / len(test), 5),
            }
        )
        metrics_rows.append(m)
        probas[model_id] = proba.astype(np.float32)
        predictions[model_id] = y_pred

        report = classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
        )
        for label in LABELS:
            r = report[label]
            per_class_rows.append(
                {
                    "model_id": model_id,
                    "model_name": info["name"],
                    "label": label,
                    "precision": round(float(r["precision"]), 4),
                    "recall": round(float(r["recall"]), 4),
                    "f1": round(float(r["f1-score"]), 4),
                    "support": int(r["support"]),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)[
        [
            "model_id",
            "model_name",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "log_loss",
            "inference_ms_test",
            "inference_ms_per_article",
        ]
    ]
    for col in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "log_loss",
    ]:
        metrics_df[col] = metrics_df[col].round(4)
    metrics_df.to_csv(RES / "model_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class_rows).to_csv(
        RES / "per_class_metrics.csv", index=False, encoding="utf-8-sig"
    )

    # Bảng dự đoán 4 model trên test + ca bất đồng
    out = pd.DataFrame(
        {
            "ID": test["ID"].values,
            "Title": meta["Title"].values,
            "Source": meta["Source"].values,
            "True_Label": y_true,
            "Content_Snippet": [
                " ".join(str(c).split())[:600] for c in meta["Content"].values
            ],
        }
    )
    for model_id in MODEL_IDS:
        info = predictor.MODEL_INFO[model_id]
        y_pred = predictions[model_id]
        out[f"pred_{model_id}"] = y_pred
        out[f"conf_{model_id}"] = np.round(probas[model_id].max(axis=1), 4)
        out[f"correct_{model_id}"] = (y_pred == y_true).astype(int)

    pred_cols = [f"pred_{m}" for m in MODEL_IDS]
    out["n_correct"] = out[[f"correct_{m}" for m in MODEL_IDS]].sum(axis=1)
    out["n_distinct_predictions"] = out[pred_cols].nunique(axis=1)
    out["unanimous"] = (out["n_distinct_predictions"] == 1).astype(int)
    out.to_csv(RES / "test_predictions.csv", index=False, encoding="utf-8-sig")

    np.savez_compressed(
        RES / "test_probabilities.npz",
        labels=np.array(LABELS),
        y_true=np.array(y_true),
        **{m: probas[m] for m in MODEL_IDS},
    )

    # Thống kê bất đồng
    n = len(out)
    n_correct_dist = out["n_correct"].value_counts().sort_index().to_dict()
    distinct_dist = out["n_distinct_predictions"].value_counts().sort_index().to_dict()
    pairwise = {}
    for a in MODEL_IDS:
        for b in MODEL_IDS:
            pairwise[f"{a}|{b}"] = round(
                float((out[f"pred_{a}"] == out[f"pred_{b}"]).mean()), 4
            )
    disagreement = {
        "n_test": int(n),
        "unanimous": int(out["unanimous"].sum()),
        "unanimous_pct": round(float(out["unanimous"].mean() * 100), 2),
        "disagreement": int((out["unanimous"] == 0).sum()),
        "disagreement_pct": round(float((out["unanimous"] == 0).mean() * 100), 2),
        "all_correct": int((out["n_correct"] == len(MODEL_IDS)).sum()),
        "all_correct_pct": round(
            float((out["n_correct"] == len(MODEL_IDS)).mean() * 100), 2
        ),
        "all_wrong": int((out["n_correct"] == 0).sum()),
        "all_wrong_pct": round(float((out["n_correct"] == 0).mean() * 100), 2),
        "n_correct_distribution": {str(k): int(v) for k, v in n_correct_dist.items()},
        "n_distinct_distribution": {str(k): int(v) for k, v in distinct_dist.items()},
        "pairwise_agreement": pairwise,
    }
    (RES / "disagreement_summary.json").write_text(
        json.dumps(disagreement, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Tin mẫu thật: ưu tiên bài mà cả 4 model đều đúng, nội dung vừa phải.
    candidates = out[
        (out["n_correct"] == len(MODEL_IDS))
        & (out["Content_Snippet"].str.len() > 200)
    ].copy()
    content_full = dict(zip(meta["ID"], meta["Content"]))
    samples = []
    for label in LABELS:
        sub = candidates[candidates["True_Label"] == label]
        if sub.empty:
            continue
        sub = sub.assign(
            _len=sub["ID"].map(lambda i: len(str(content_full.get(i, ""))))
        ).sort_values("_len")
        # chọn bài có độ dài vừa phải (khoảng 700–2500 ký tự), fallback bài ngắn nhất
        mid = sub[(sub["_len"] >= 700) & (sub["_len"] <= 2500)]
        row = (mid if not mid.empty else sub).iloc[0]
        samples.append(
            {
                "id": str(row["ID"]),
                "title": str(row["Title"]),
                "content": str(content_full[row["ID"]]),
                "true_label": str(row["True_Label"]),
                "source": str(row["Source"]),
            }
        )
        if len(samples) == 8:
            break
    (RES / "sample_articles.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Link mẫu: một bài đã được cả 4 model dự đoán đúng cho mỗi nguồn báo.
    url_by_id = dict(zip(meta["ID"], meta["URL"]))
    link_candidates = out[out["n_correct"] == len(MODEL_IDS)].copy()
    link_candidates["URL"] = link_candidates["ID"].map(url_by_id)
    sample_links = []
    used_link_labels = set()
    for site in ["VnExpress", "TuoiTre", "ThanhNien", "DanTri", "VietnamNet"]:
        sub = link_candidates[link_candidates["Source"] == site]
        if sub.empty:
            continue
        diverse = sub[~sub["True_Label"].isin(used_link_labels)]
        row = (diverse if not diverse.empty else sub).iloc[0]
        used_link_labels.add(str(row["True_Label"]))
        sample_links.append(
            {
                "site": site,
                "url": str(row["URL"]),
                "title": str(row["Title"]),
                "true_label": str(row["True_Label"]),
            }
        )
    (RES / "sample_links.json").write_text(
        json.dumps(sample_links, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    benchmark_info = {
        "n_test": int(n),
        "repeats": 5,
        "warmup": 1,
        "statistic": "median",
        "scope": "predict_proba(predict) trên X_test TF-IDF (883 × 10.000); MLP gồm chuyển sparse → dense float32; không gồm tiền xử lý văn bản và TF-IDF transform.",
        "hardware_note": "Cùng một máy, Python 3.12, .venv.",
    }
    (RES / "benchmark_info.json").write_text(
        json.dumps(benchmark_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== METRICS ===")
    print(metrics_df.to_string(index=False))
    print("\n=== DISAGREEMENT ===")
    print(json.dumps(disagreement, ensure_ascii=False, indent=2))
    print("\n=== SAMPLES ===")
    for s in samples:
        print("-", s["true_label"], "|", s["title"][:90], "|", len(s["content"]), "chars")
    print("\nDone. Saved to", RES)


if __name__ == "__main__":
    main()
