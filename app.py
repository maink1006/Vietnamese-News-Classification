"""News Classifier — Streamlit demo cho đồ án phân loại tin tức tiếng Việt.

Chạy:
    .venv/bin/streamlit run app.py

Giao diện lấy cảm hứng từ `News Classifier.html` (nền tối, tím neon + vàng gold),
nhưng toàn bộ số liệu, dự đoán và xác suất đều là dữ liệu thật của 4 mô hình.
"""

from __future__ import annotations

import html as html_lib
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics import confusion_matrix

import predictor
from predictor import MODEL_IDS, MODEL_INFO, LABELS, class_icon, class_label
from preprocessing import preprocess_document

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="News Classifier — Phân loại tin tức tiếng Việt",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import parser của bước 4; app chỉ dùng cho tính năng dán link.
sys.path.insert(0, str(ROOT / "crawl"))
try:  # pragma: no cover - phụ thuộc môi trường
    from step4_parsers import parse_article
except Exception:  # pragma: no cover
    parse_article = None


# ======================================================================
# Tài nguyên đã sinh sẵn (results/) — cache để không đọc lại mỗi rerun
# ======================================================================
@st.cache_data(show_spinner=False)
def get_metrics() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "model_metrics.csv")


@st.cache_data(show_spinner=False)
def get_per_class() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "per_class_metrics.csv")


@st.cache_data(show_spinner=False)
def get_test_predictions() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "test_predictions.csv", encoding="utf-8-sig")
    df = df.reset_index(drop=True)
    df["_row"] = df.index
    return df


@st.cache_data(show_spinner=False)
def get_probabilities():
    z = np.load(RESULTS / "test_probabilities.npz", allow_pickle=False)
    return {m: z[m] for m in MODEL_IDS}, list(z["labels"])


@st.cache_data(show_spinner=False)
def get_json_file(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_samples():
    return json.loads((RESULTS / "sample_articles.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_top_terms():
    path = ROOT / "outputs" / "eda" / "statistics" / "10_chi2_top_terms.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig", index_col=0)


# ======================================================================
# CSS / thành phần HTML nhỏ
# ======================================================================
def inject_css():
    css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


esc = html_lib.escape


def fmt_pct(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%"


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}".replace(",", ".")
    except Exception:
        return str(value)


def hero(title_html: str, subtitle: str, chips: list[str] | None = None):
    chips_html = ""
    if chips:
        chips_html = (
            '<div class="nc-hero-chips">'
            + "".join(f'<span class="nc-chip">{esc(c)}</span>' for c in chips)
            + "</div>"
        )
    st.markdown(
        f'<div class="nc-hero"><h1>{title_html}</h1>'
        f"<p>{esc(subtitle)}</p>{chips_html}</div>",
        unsafe_allow_html=True,
    )


def stat_cards(items):
    """items: list of (value, label) hoặc (value, label, sub)."""
    cells = []
    for item in items:
        if len(item) == 2:
            value, label = item
            sub = ""
        else:
            value, label, sub = item
        sub_html = f'<div class="s">{esc(str(sub))}</div>' if sub else ""
        cells.append(
            f'<div class="nc-stat"><div class="v">{esc(str(value))}</div>'
            f'<div class="l">{esc(str(label))}</div>{sub_html}</div>'
        )
    st.markdown(f'<div class="nc-stats">{"".join(cells)}</div>', unsafe_allow_html=True)


def hbar_rows(items, value_fmt=lambda x: x):
    """items: list of (label, count, pct) — vẽ các thanh ngang đơn giản."""
    max_count = max((x[1] for x in items), default=1) or 1
    rows = []
    for label, count, pct in items:
        width = max(0.5, count / max_count * 100)
        rows.append(
            '<div class="nc-prob-row nc-hbar-row">'
            f'<div class="nc-prob-name">{esc(str(label))}</div>'
            f'<div class="nc-prob-track"><div class="nc-prob-fill" style="width:{width:.2f}%"></div></div>'
            f'<div class="nc-prob-val">{esc(str(value_fmt(count)))} <span class="nc-muted">· {pct:.1f}%</span></div>'
            "</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_probability_bars(probs: np.ndarray):
    order = np.argsort(probs)[::-1]
    rows = []
    for rank, i in enumerate(order):
        pct = float(probs[i]) * 100.0
        top = "top" if rank == 0 else ""
        rows.append(
            f'<div class="nc-prob-row {top}">'
            f'<div class="nc-prob-name">{class_icon(LABELS[i])} {esc(LABELS[i])}</div>'
            f'<div class="nc-prob-track"><div class="nc-prob-fill" style="width:{max(0.5, pct):.2f}%"></div></div>'
            f'<div class="nc-prob-val">{pct:.2f}%</div>'
            "</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_label_card(result: dict, subtitle: str = "Tin tức thuộc về"):
    label = result["label"]
    card = (
        '<div class="nc-result-card">'
        f'<div class="nc-result-eyebrow">{esc(subtitle)}</div>'
        f'<div class="nc-result-icon">{class_icon(label)}</div>'
        f'<div class="nc-result-big">{esc(label)}</div>'
        '<div class="nc-result-eyebrow">Độ tin cậy</div>'
        f'<div class="nc-result-conf">{result["confidence"] * 100:.2f}%</div>'
        f'<div class="nc-result-meta">{esc(result["model_name"])}<br>'
        f'Suy luận mô hình {result["inference_ms"]:.2f} ms</div>'
        "</div>"
    )
    st.markdown(card, unsafe_allow_html=True)


def confusion_html(cm: np.ndarray) -> str:
    n = len(LABELS)
    max_off = max(
        (int(cm[i, j]) for i in range(n) for j in range(n) if i != j), default=1
    )
    max_off = max(max_off, 1)
    head = "".join(
        f'<th style="writing-mode:vertical-rl; transform:rotate(180deg);">{esc(lbl)}</th>'
        for lbl in LABELS
    )
    rows = [f'<tr><th class="corner"></th>{head}</tr>']
    for i, true_label in enumerate(LABELS):
        row_sum = max(int(cm[i].sum()), 1)
        cells = []
        for j in range(n):
            count = int(cm[i, j])
            pct = count / row_sum * 100
            if i == j:
                alpha = 0.10 + 0.55 * (count / row_sum if row_sum else 0)
                bg = f"rgba(64, 217, 154, {alpha:.3f})"
                cls = "diag"
            else:
                alpha = 0.05 + 0.45 * (count / max_off if count else 0)
                bg = f"rgba(240, 100, 121, {alpha:.3f})"
                cls = "zero" if count == 0 else ""
            cells.append(
                f'<td class="{cls}" style="background:{bg};">'
                f'<span class="c">{count}</span><span class="p">{pct:.1f}%</span></td>'
            )
        rows.append(
            f'<tr><th class="rowlab">{esc(true_label)}</th>{"".join(cells)}</tr>'
        )
    return f'<div class="nc-cm-wrap"><table class="nc-cm">{"".join(rows)}</table></div>'


def probability_matrix_html(probs_by_model: dict, highlight_label: str | None = None) -> str:
    """Bảng 8 lớp × 4 mô hình; tô đậm lớp có xác suất cao nhất mỗi cột."""
    model_ids = list(probs_by_model.keys())
    best_idx = {
        mid: int(np.argmax(probs_by_model[mid])) for mid in model_ids
    }
    head = "".join(
        f"<th>{esc(MODEL_INFO[mid]['icon'])} {esc(MODEL_INFO[mid]['name'])}</th>"
        for mid in model_ids
    )
    rows = [f"<tr><th>Lớp</th>{head}</tr>"]
    for j, label in enumerate(LABELS):
        row_cls = ' style="background:rgba(242,185,75,0.05);"' if label == highlight_label else ""
        cells = []
        for mid in model_ids:
            pct = probs_by_model[mid][j] * 100
            cls = "best" if j == best_idx[mid] else ""
            cells.append(
                f'<td class="num {cls}">{pct:.1f}%</td>'
            )
        rows.append(f"<tr{row_cls}><td>{class_icon(label)} {esc(label)}</td>{''.join(cells)}</tr>")
    return f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>'


def render_model_cards(metrics: pd.DataFrame, selected: str | None = None):
    acc = metrics.set_index("model_id")["accuracy"].to_dict()
    cards = []
    for mid in MODEL_IDS:
        info = MODEL_INFO[mid]
        on = "on" if selected == mid else ""
        cards.append(
            f'<div class="nc-model-card {on}">'
            f'<span class="icon">{info["icon"]}</span><b>{esc(info["name"])}</b>'
            f'<small>{esc(info["kind"])} · Acc {acc.get(mid, 0) * 100:.2f}%</small>'
            f'<small>{esc(info["description"])}</small>'
            "</div>"
        )
    st.markdown(f'<div class="nc-model-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


# ======================================================================
# Sidebar / navigation
# ======================================================================
PAGE_LABELS = {
    "dashboard": "🏠 Dashboard",
    "compare": "⚔️ So sánh mô hình",
    "disagreement": "🧩 Phân tích khác biệt",
    "stats": "📊 Thống kê",
    "history": "🕘 Lịch sử",
    "about": "ℹ️ Giới thiệu",
}


def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="nc-side-brand">News<b>Classifier</b></div>'
            '<div class="nc-side-sub">Phân tích tin tức bằng AI</div>',
            unsafe_allow_html=True,
        )
        for page_key, label in PAGE_LABELS.items():
            if st.button(
                label,
                key=f"nav_{page_key}",
                width="stretch",
                type="primary" if st.session_state.page == page_key else "secondary",
            ):
                st.session_state.page = page_key
                st.rerun()
        st.markdown(
            '<div class="nc-side-chip">'
            "<b>8 chủ đề</b> · 5.898 bài báo<br>"
            "<b>4 mô hình</b>: NB · LR · SVM · MLP<br>"
            "TF-IDF 10.000 đặc trưng"
            "</div>"
            '<div class="nc-side-foot">Đồ án NLP · Dữ liệu chỉ dùng cho học tập.<br>'
            "Giao diện lấy cảm hứng từ bản mẫu News Classifier.</div>",
            unsafe_allow_html=True,
        )


# ======================================================================
# Dashboard — phân loại văn bản / link
# ======================================================================
MODEL_CHOICES = {
    "🎲 Naive Bayes": "naive_bayes",
    "📉 Logistic Regression": "logistic_regression",
    "✳️ SVM": "svm",
    "🧠 MLP": "mlp",
    "⚡ So sánh tất cả": "all",
}
MODEL_ID_TO_CHOICE = {v: k for k, v in MODEL_CHOICES.items()}


def _fill_sample(i: int):
    samples = get_samples()
    if 0 <= i < len(samples):
        s = samples[i]
        st.session_state["input_title"] = s["title"]
        st.session_state["input_content"] = s["content"]
        st.session_state["last_analysis"] = None


def _clear_text_inputs():
    st.session_state["input_title"] = ""
    st.session_state["input_content"] = ""
    st.session_state["last_analysis"] = None


def _record_history(state: dict):
    """Ghi 1 dòng / model (nếu so sánh tất cả) vào lịch sử phiên."""
    now = datetime.now().strftime("%H:%M:%S · %d/%m/%Y")
    title = state.get("title") or (state.get("content", "")[:90] + "…")
    source = state.get("site") or "Văn bản"
    entries = []
    for r in state["results"]:
        entries.append(
            {
                "time": now,
                "title": title,
                "source": source,
                "model": r["model_name"],
                "label": r["label"],
                "confidence": round(float(r["confidence"]) * 100, 2),
                "inference_ms": round(float(r["inference_ms"]), 2),
            }
        )
    st.session_state.history = (entries + st.session_state.history)[:300]


def _run_text_analysis(model_choice: str):
    st.session_state.last_analysis = None
    title = (st.session_state.get("input_title") or "").strip()
    content = (st.session_state.get("input_content") or "").strip()
    if len(content) < 20:
        st.error("Hãy nhập nội dung bài báo ít nhất 20 ký tự.")
        return
    try:
        t0 = time.perf_counter()
        with st.spinner("Đang tiền xử lý và phân loại…"):
            processed = preprocess_document(title, content)
            if not processed.strip():
                st.warning("Văn bản rỗng sau tiền xử lý. Hãy thử nội dung khác.")
                return
            if model_choice == "all":
                results = predictor.predict_all(processed)
            else:
                results = [predictor.predict_one(model_choice, processed)]
            total_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        st.error(f"Không phân loại được: {exc}")
        return

    state = {
        "kind": "text",
        "title": title,
        "content": content,
        "processed": processed,
        "model_choice": model_choice,
        "results": results,
        "total_ms": round(total_ms, 2),
        "timestamp": datetime.now().strftime("%H:%M:%S · %d/%m/%Y"),
        "site": None,
        "url": None,
    }
    st.session_state.last_analysis = state
    _record_history(state)


SITE_BY_HOST = {
    "vnexpress.net": "VnExpress",
    "tuoitre.vn": "TuoiTre",
    "thanhnien.vn": "ThanhNien",
    "dantri.com.vn": "DanTri",
    "vietnamnet.vn": "VietnamNet",
}

LINK_HEADERS = {
    "User-Agent": "student-research-bot/1.0 (do-an-phan-loai-tin-tuc; hoc tap, toc do thap)",
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.5",
}


def _site_for_url(url: str) -> str | None:
    try:
        host = urlparse(url).netloc.lower().split(":")[0]
    except Exception:
        return None
    if host.startswith("www."):
        host = host[4:]
    for domain, site in SITE_BY_HOST.items():
        if host == domain or host.endswith("." + domain):
            return site
    return None


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_article(url: str) -> dict:
    site = _site_for_url(url)
    if site is None:
        raise ValueError(
            "Chỉ hỗ trợ 5 báo: VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí, VietnamNet."
        )
    if parse_article is None:
        raise RuntimeError("Chưa nạp được parser bài báo (crawl/step4_parsers.py).")

    resp = requests.get(url, headers=LINK_HEADERS, timeout=25)
    resp.raise_for_status()
    article = parse_article(
        site,
        resp.text,
        url,
        {"Title": "", "Author": "", "Published_Date": None},
    )
    title = (article.get("Title") or "").strip()
    content = (article.get("Content") or "").strip()
    if not content:
        raise ValueError("Không tìm thấy nội dung bài báo trong trang.")
    return {
        "site": site,
        "title": title,
        "content": content,
        "url": url,
    }


def _run_link_analysis(model_choice: str):
    st.session_state.last_analysis = None
    url = (st.session_state.get("url_input") or "").strip()
    if not url:
        st.error("Hãy nhập đường dẫn bài báo.")
        return
    if _site_for_url(url) is None:
        st.error(
            "Chỉ hỗ trợ link của VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí và VietnamNet."
        )
        return
    try:
        t0 = time.perf_counter()
        with st.spinner("Đang tải bài báo và phân loại…"):
            article = fetch_article(url)
            processed = preprocess_document(article["title"], article["content"])
            if not processed.strip():
                st.warning("Nội dung rỗng sau tiền xử lý.")
                return
            if model_choice == "all":
                results = predictor.predict_all(processed)
            else:
                results = [predictor.predict_one(model_choice, processed)]
            total_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"Không lấy được nội dung từ link: {exc}. "
            "Bạn có thể dán nội dung bài báo vào tab bên cạnh."
        )
        return

    state = {
        "kind": "link",
        "title": article["title"],
        "content": article["content"],
        "processed": processed,
        "model_choice": model_choice,
        "results": results,
        "total_ms": round(total_ms, 2),
        "timestamp": datetime.now().strftime("%H:%M:%S · %d/%m/%Y"),
        "site": article["site"],
        "url": url,
    }
    st.session_state.last_analysis = state
    _record_history(state)


def render_history_footer(state: dict):
    st.markdown(
        f'<div class="nc-note" style="margin-top:8px;">'
        f'Phân tích lúc {esc(state.get("timestamp", ""))} · '
        f'Tổng thời gian {state.get("total_ms", 0):.0f} ms'
        + (f' · Nguồn: {esc(state.get("site", ""))}' if state.get("site") else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def render_single_result(state: dict):
    r = state["results"][0]
    col1, col2 = st.columns([0.85, 1.35], gap="large")
    with col1:
        render_label_card(r)
    with col2:
        with st.container(border=True):
            st.markdown("#### Xác suất 8 lớp phân loại")
            render_probability_bars(r["probabilities"])
    st.caption(
        f"Mô hình: {r['model_name']} · Suy luận {r['inference_ms']:.2f} ms"
    )
    if state.get("kind") == "link":
        st.caption(f"Nguồn: {state.get('site', '')} · {state.get('url', '')}")
        with st.expander("Nội dung đã crawl"):
            st.write(state["content"][:5000])
    with st.expander("Văn bản sau tiền xử lý"):
        st.write(state["processed"][:8000])


def render_all_result(state: dict):
    results = state["results"]
    label_counts = Counter(r["label"] for r in results)
    majority_label, majority_count = label_counts.most_common(1)[0]
    if len(label_counts) == 1:
        st.success(f"Cả 4 mô hình đồng thuận: {class_icon(majority_label)} {majority_label}")
    else:
        st.warning(
            f"Các mô hình không đồng thuận. Bỏ phiếu đa số: "
            f"{class_icon(majority_label)} {majority_label} ({majority_count}/4 mô hình)."
        )

    # Bảng tóm tắt
    rows = ["<tr><th>Mô hình</th><th>Dự đoán</th><th>Độ tin cậy</th><th class='num'>Suy luận (ms)</th></tr>"]
    for r in results:
        info = MODEL_INFO[r["model_id"]]
        rows.append(
            f'<tr><td>{info["icon"]} <b>{esc(info["name"])}</b></td>'
            f"<td>{class_icon(r['label'])} {esc(r['label'])}</td>"
            f'<td class="gold">{r["confidence"] * 100:.2f}%</td>'
            f'<td class="num">{r["inference_ms"]:.2f}</td></tr>'
        )
    st.markdown(
        f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nc-section-title">Xác suất 8 lớp của 4 mô hình</div>', unsafe_allow_html=True)
    probs = {r["model_id"]: r["probabilities"] for r in results}
    st.markdown(probability_matrix_html(probs), unsafe_allow_html=True)
    st.caption("Mỗi cột là một mô hình; giá trị tô vàng là lớp có xác suất cao nhất của cột đó.")

    with st.expander("Xem chi tiết xác suất dạng thanh cho từng mô hình"):
        tabs = st.tabs([MODEL_INFO[r["model_id"]]["name"] for r in results])
        for tab, r in zip(tabs, results):
            with tab:
                st.markdown(
                    f"**{MODEL_INFO[r['model_id']]['icon']} {r['model_name']}** — "
                    f"dự đoán **{r['label']}** ({r['confidence'] * 100:.2f}%)"
                )
                render_probability_bars(r["probabilities"])

    if state.get("kind") == "link":
        st.caption(f"Nguồn: {state.get('site', '')} · {state.get('url', '')}")
        with st.expander("Nội dung đã crawl"):
            st.write(state["content"][:5000])
    with st.expander("Văn bản sau tiền xử lý"):
        st.write(state["processed"][:8000])


def render_analysis(state: dict):
    st.markdown('<div class="nc-section-title">Kết quả phân tích</div>', unsafe_allow_html=True)
    if state.get("title"):
        st.markdown(f"**{esc(state['title'])}**", unsafe_allow_html=True)
    if state.get("model_choice") == "all":
        render_all_result(state)
    else:
        render_single_result(state)
    render_history_footer(state)


def page_dashboard():
    metrics = get_metrics()
    hero(
        "News <b>Classifier</b>",
        "Hiểu tin tức. Khám phá chủ đề. Được hỗ trợ bởi AI.",
        ["4 mô hình", "8 chủ đề", "5.898 bài báo", "TF-IDF 10.000 chiều"],
    )

    with st.container(border=True):
        st.markdown('<div class="nc-section-title">Chọn mô hình</div>', unsafe_allow_html=True)
        selected_label = st.pills(
            "Chọn mô hình",
            options=list(MODEL_CHOICES.keys()),
            default=MODEL_ID_TO_CHOICE["mlp"],
            key="model_pick",
            label_visibility="collapsed",
            width="stretch",
        )
        selected_model = MODEL_CHOICES.get(selected_label or "", "mlp")
        render_model_cards(metrics, selected=None if selected_model == "all" else selected_model)
        if selected_model == "all":
            st.caption("Đang chọn **So sánh tất cả** — chạy cả 4 mô hình trên cùng một bài.")
        else:
            info = MODEL_INFO[selected_model]
            st.caption(f"{info['detail']} — {info['description']}")

        tabs = st.tabs(["📄 Dán văn bản", "🔗 Nhập link"], key="input_tabs")

        text_clicked = False
        link_clicked = False

        with tabs[0]:
            st.text_input(
                "Tiêu đề (tùy chọn)",
                key="input_title",
                placeholder="Dán tiêu đề bài báo…",
            )
            st.text_area(
                "Nội dung bài báo",
                key="input_content",
                height=230,
                placeholder="Dán nội dung tin tức vào đây…",
            )
            n_chars = len(st.session_state.get("input_content", "") or "")
            st.markdown(
                f'<div class="nc-note" style="text-align:right;">{n_chars:,} ký tự</div>'.replace(
                    ",", "."
                ),
                unsafe_allow_html=True,
            )
            st.markdown('<div class="nc-note">Tin mẫu thật từ tập test:</div>', unsafe_allow_html=True)
            samples = get_samples()
            sample_cols = st.columns(len(samples)) if samples else []
            for i, (col, s) in enumerate(zip(sample_cols, samples)):
                with col:
                    st.button(
                        f"{class_icon(s['true_label'])} {s['true_label']}",
                        key=f"sample_{i}",
                        on_click=_fill_sample,
                        args=(i,),
                        width="stretch",
                    )
                    st.caption(s["title"][:55] + ("…" if len(s["title"]) > 55 else ""))
            st.button("🧹 Xóa nội dung", key="clear_text_btn", on_click=_clear_text_inputs)
            text_clicked = st.button(
                "✨ Phân loại",
                type="primary",
                key="btn_classify_text",
                width="stretch",
            )

        with tabs[1]:
            st.text_input(
                "Đường dẫn bài báo",
                key="url_input",
                placeholder="https://vnexpress.net/…",
            )
            st.caption(
                "Hỗ trợ 5 báo: VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí, VietnamNet. "
                "Nếu không tải được nội dung, hãy dán văn bản ở tab bên cạnh."
            )
            link_clicked = st.button(
                "🔗 Lấy nội dung & phân loại",
                type="primary",
                key="btn_classify_link",
                width="stretch",
            )

    if text_clicked:
        _run_text_analysis(selected_model)
    if link_clicked:
        _run_link_analysis(selected_model)

    last = st.session_state.get("last_analysis")
    if last:
        render_analysis(last)
    else:
        st.markdown(
            '<div class="nc-empty">Chọn một tin mẫu hoặc dán nội dung rồi bấm '
            "<b>Phân loại</b> để xem kết quả.</div>",
            unsafe_allow_html=True,
        )


# ======================================================================
# So sánh mô hình
# ======================================================================
def _metrics_table_html(metrics: pd.DataFrame) -> str:
    cols = [
        ("accuracy", "Accuracy", True),
        ("precision_macro", "Precision (macro)", True),
        ("recall_macro", "Recall (macro)", True),
        ("f1_macro", "F1 (macro)", True),
        ("f1_weighted", "F1 (weighted)", True),
        ("log_loss", "Log loss", False),
        ("inference_ms_883", "Suy luận (ms/883 bài)", False),
    ]
    best = {}
    for key, _, higher in cols:
        best[key] = metrics[key].max() if higher else metrics[key].min()

    header = (
        "<tr><th>Mô hình</th>"
        + "".join(
            f'<th class="num">{title}</th>'
            for _, title, _ in cols
        )
        + "</tr>"
    )
    rows = [header]
    for _, row in metrics.iterrows():
        info = MODEL_INFO[row["model_id"]]
        cells = []
        for key, _, higher in cols:
            val = row[key]
            if key == "log_loss":
                text = f"{val:.4f}"
            elif key == "inference_ms_883":
                text = f"{val:.2f}"
            else:
                text = f"{val * 100:.2f}%"
            cls = "num best" if abs(val - best[key]) < 1e-12 else "num"
            cells.append(f'<td class="{cls}">{text}</td>')
        rows.append(
            f"<tr><td>{info['icon']} <b>{esc(info['name'])}</b></td>"
            + "".join(cells)
            + "</tr>"
        )
    return f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>'


def _model_metrics_chart(metrics: pd.DataFrame):
    long = metrics.melt(
        id_vars=["model_id", "model_name"],
        value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
        var_name="metric",
        value_name="value",
    )
    label_map = {
        "accuracy": "Accuracy",
        "precision_macro": "Precision",
        "recall_macro": "Recall",
        "f1_macro": "F1",
    }
    long["metric_label"] = long["metric"].map(label_map)
    order = metrics.sort_values("f1_macro", ascending=False)["model_name"].tolist()
    colors = [
        MODEL_INFO[mid]["color"]
        for mid in metrics.sort_values("f1_macro", ascending=False)["model_id"].tolist()
    ]

    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "metric_label:N",
                title=None,
                sort=["Accuracy", "Precision", "Recall", "F1"],
                axis=alt.Axis(labelColor="#D7D8E8", labelAngle=0, labelFontSize=12),
            ),
            xOffset=alt.XOffset("model_name:N", sort=order),
            y=alt.Y(
                "value:Q",
                title="Giá trị",
                scale=alt.Scale(domain=[0.85, 1.0]),
                axis=alt.Axis(format="%", labelColor="#9294AC", titleColor="#9294AC", gridColor="rgba(255,255,255,0.07)"),
            ),
            color=alt.Color(
                "model_name:N",
                title=None,
                scale=alt.Scale(domain=order, range=colors),
                legend=alt.Legend(orient="top", labelColor="#F4F3F8", symbolType="square"),
            ),
            tooltip=[
                alt.Tooltip("model_name:N", title="Mô hình"),
                alt.Tooltip("metric_label:N", title="Chỉ số"),
                alt.Tooltip("value:Q", title="Giá trị", format=".2%"),
            ],
        )
        .properties(height=340, background="rgba(0,0,0,0)")
        .configure_view(strokeWidth=0)
        .configure_axis(
            domainColor="rgba(255,255,255,0.12)",
            tickColor="rgba(255,255,255,0.12)",
        )
    )
    st.altair_chart(chart, width="stretch")


def page_compare():
    metrics = get_metrics().copy()
    metrics["_order"] = metrics["model_id"].map({m: i for i, m in enumerate(MODEL_IDS)})
    metrics = metrics.sort_values("f1_macro", ascending=False).reset_index(drop=True)

    df_test = get_test_predictions()
    n_test = len(df_test)
    hero(
        "So sánh <b>mô hình</b>",
        f"Cùng một tập test {n_test} bài, cùng TF-IDF 10.000 chiều, cùng split canonical 70/15/15.",
        ["Accuracy", "Precision", "Recall", "F1", "Confusion Matrix", "Thời gian suy luận"],
    )
    stat_cards(
        [
            (str(n_test), "bài test", "đánh giá cuối cùng"),
            ("8", "chủ đề", "Công nghệ → Thể thao"),
            ("4", "mô hình", "NB · LR · SVM · MLP"),
            ("10.000", "đặc trưng TF-IDF", "1–2 gram · min_df 2"),
        ]
    )

    st.markdown('<div class="nc-section-title">1 · Chỉ số tổng hợp</div>', unsafe_allow_html=True)
    st.markdown(_metrics_table_html(metrics), unsafe_allow_html=True)
    st.caption(
        "Precision / Recall / F1 trong bảng là trung bình macro (mỗi lớp được tính đều). "
        "Màu vàng là giá trị tốt nhất của mỗi cột. SVM dùng bản LinearSVC + sigmoid calibration (CV = 5) để có xác suất. "
        "Log loss càng thấp càng tốt."
    )

    _model_metrics_chart(metrics)
    st.caption("Trục tung bắt đầu từ 85% để thấy rõ khác biệt giữa các mô hình.")

    st.markdown('<div class="nc-section-title">2 · Thời gian suy luận</div>', unsafe_allow_html=True)
    time_df = get_metrics().sort_values("inference_ms_883").reset_index(drop=True)
    time_order = time_df["model_name"].tolist()
    time_colors = [
        MODEL_INFO[mid]["color"]
        for mid in time_df["model_id"].tolist()
    ]
    time_df["_time_label"] = time_df["inference_ms_883"].map(lambda v: f"{v:.2f} ms")
    time_max = float(time_df["inference_ms_883"].max())
    time_bars = (
        alt.Chart(time_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            y=alt.Y(
                "model_name:N",
                title=None,
                sort=time_order,
                axis=alt.Axis(labelColor="#D7D8E8", labelFontSize=12),
            ),
            x=alt.X(
                "inference_ms_883:Q",
                title="ms cho 883 bài",
                scale=alt.Scale(domain=[0, time_max * 1.28]),
                axis=alt.Axis(labelColor="#9294AC", titleColor="#9294AC", gridColor="rgba(255,255,255,0.07)"),
            ),
            color=alt.Color(
                "model_name:N",
                scale=alt.Scale(domain=time_order, range=time_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("model_name:N", title="Mô hình"),
                alt.Tooltip("inference_ms_883:Q", title="ms / 883 bài", format=".3f"),
                alt.Tooltip("inference_ms_per_article:Q", title="ms / bài", format=".5f"),
            ],
        )
    )
    time_labels = (
        alt.Chart(time_df)
        .mark_text(
            align="left",
            baseline="middle",
            dx=4,
            color="#F4F3F8",
            fontSize=11,
        )
        .encode(
            y=alt.Y("model_name:N", sort=time_order),
            x=alt.X("inference_ms_883:Q"),
            text=alt.Text("_time_label:N"),
        )
    )
    time_chart = (
        alt.layer(time_bars, time_labels)
        .resolve_scale(x="shared", y="shared")
        .properties(height=220, background="rgba(0,0,0,0)")
        .configure_view(strokeWidth=0)
        .configure_axis(
            domainColor="rgba(255,255,255,0.12)",
            tickColor="rgba(255,255,255,0.12)",
        )
    )
    st.altair_chart(time_chart, width="stretch")
    fastest = time_df.iloc[0]
    slowest = time_df.iloc[-1]
    st.caption(
        f"Nhanh nhất: **{fastest['model_name']}** ({fastest['inference_ms_883']:.2f} ms cho 883 bài) · "
        f"Chậm nhất: **{slowest['model_name']}** ({slowest['inference_ms_883']:.2f} ms). "
        "Đo median 5 lần sau 1 warm-up, chỉ gồm bước suy luận trên X_test TF-IDF "
        "(MLP có chuyển sparse → dense); không gồm tiền xử lý và TF-IDF transform. "
        "Số đo phụ thuộc phần cứng."
    )

    st.markdown('<div class="nc-section-title">3 · Confusion Matrix</div>', unsafe_allow_html=True)
    cm_model = st.selectbox(
        "Chọn mô hình để xem confusion matrix",
        options=MODEL_IDS,
        format_func=lambda m: f"{MODEL_INFO[m]['icon']} {MODEL_INFO[m]['name']}",
        key="cm_model",
    )
    y_true = df_test["True_Label"].values
    y_pred = df_test[f"pred_{cm_model}"].values
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    st.markdown(confusion_html(cm), unsafe_allow_html=True)
    st.caption(
        "Hàng: nhãn thật; cột: nhãn dự đoán. Xanh = đúng, đỏ = nhầm; "
        "mỗi ô ghi số bài và tỷ lệ theo hàng (recall của lớp đó)."
    )

    pairs = []
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), 100 * cm[i, j] / max(int(cm[i].sum()), 1), LABELS[i], LABELS[j]))
    pairs.sort(reverse=True)
    if pairs:
        pair_rows = [
            "<tr><th>Thật → Dự đoán</th><th class='num'>Số bài</th><th class='num'>% theo hàng</th></tr>"
        ]
        for count, pct, true_lbl, pred_lbl in pairs[:6]:
            pair_rows.append(
                f"<tr><td>{esc(true_lbl)} → <b>{esc(pred_lbl)}</b></td>"
                f'<td class="num">{count}</td><td class="num">{pct:.2f}%</td></tr>'
            )
        st.markdown(
            '<div class="nc-note" style="margin-top:10px;">Cặp nhầm lẫn chính của mô hình đang chọn:</div>'
            + f'<div class="nc-table-wrap"><table class="nc-table">{"".join(pair_rows)}</table></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="nc-section-title">4 · F1 theo từng lớp</div>', unsafe_allow_html=True)
    pc = get_per_class()
    pivot = pc.pivot(index="label", columns="model_id", values="f1").reindex(index=LABELS, columns=MODEL_IDS)
    header = "<tr><th>Lớp</th>" + "".join(
        f"<th class=\"num\">{MODEL_INFO[m]['icon']} {esc(MODEL_INFO[m]['name'])}</th>"
        for m in MODEL_IDS
    ) + "</tr>"
    rows = [header]
    for label in LABELS:
        values = pivot.loc[label]
        row_best = values.max()
        cells = []
        for m in MODEL_IDS:
            v = float(values[m])
            cls = "num best" if abs(v - row_best) < 1e-12 else "num"
            cells.append(f'<td class="{cls}">{v:.4f}</td>')
        rows.append(f"<tr><td>{class_icon(label)} {esc(label)}</td>{''.join(cells)}</tr>")
    st.markdown(
        f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>',
        unsafe_allow_html=True,
    )
    st.caption("F1-score từng lớp trên 883 bài test; vàng là mô hình tốt nhất cho lớp đó.")

    with st.expander("Per-class Precision / Recall / F1 chi tiết (.csv)"):
        st.dataframe(
            pc,
            width="stretch",
            hide_index=True,
            height=260,
        )

    st.download_button(
        "⬇ Tải model_metrics.csv",
        data=(RESULTS / "model_metrics.csv").read_bytes(),
        file_name="model_metrics.csv",
        mime="text/csv",
        key="download_metrics",
    )


# ======================================================================
# Phân tích khác biệt dự đoán
# ======================================================================
def pairwise_agreement_html(summary: dict) -> str:
    pa = summary["pairwise_agreement"]
    header = "<tr><th>Mô hình</th>" + "".join(
        f"<th class='num'>{MODEL_INFO[m]['icon']} {esc(MODEL_INFO[m]['short'])}</th>"
        for m in MODEL_IDS
    ) + "</tr>"
    rows = [header]
    for a in MODEL_IDS:
        cells = []
        for b in MODEL_IDS:
            val = pa[f"{a}|{b}"]
            alpha = 0.05 + 0.45 * max(0.0, min(1.0, (val - 0.90) / 0.10))
            cells.append(
                f'<td class="num" style="background:rgba(64,217,154,{alpha:.2f});">{val * 100:.2f}%</td>'
            )
        rows.append(
            f"<tr><td>{MODEL_INFO[a]['icon']} {esc(MODEL_INFO[a]['name'])}</td>{''.join(cells)}</tr>"
        )
    return f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>'


def page_disagreement():
    df = get_test_predictions()
    summary = get_json_file("disagreement_summary.json")
    probs_by_model, _ = get_probabilities()

    hero(
        "Phân tích <b>khác biệt</b>",
        "Khi 4 mô hình không đồng ý: ai đúng, sai ở đâu, và xác suất 8 lớp ra sao?",
        [
            f"{summary['n_test']} bài test",
            f"{summary['disagreement']} ca bất đồng",
            "Bỏ phiếu đa số",
            "Xác suất 8 lớp",
        ],
    )

    stat_cards(
        [
            (f"{summary['disagreement']}", "ca bất đồng", f"{summary['disagreement_pct']:.2f}% tập test"),
            (f"{summary['unanimous']}", "ca đồng thuận", f"{summary['unanimous_pct']:.2f}% tập test"),
            (f"{summary['all_correct']}", "cả 4 mô hình đúng", f"{summary['all_correct_pct']:.2f}%"),
            (f"{summary['all_wrong']}", "cả 4 mô hình sai", f"{summary['all_wrong_pct']:.2f}%"),
        ]
    )

    # Phân bố số mô hình đúng
    dist = summary["n_correct_distribution"]
    parts = []
    for k in ["0", "1", "2", "3", "4"]:
        parts.append(
            f'<span class="nc-chip"><b>{k}</b> mô hình đúng: '
            f'{dist.get(k, 0)} bài</span>'
        )
    st.markdown(
        '<div style="margin: 0 0 8px 0;">' + "".join(parts) + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nc-section-title">Mức đồng thuận giữa các cặp mô hình</div>', unsafe_allow_html=True)
    st.markdown(pairwise_agreement_html(summary), unsafe_allow_html=True)
    st.caption(
        "Tỷ lệ hai mô hình dự đoán cùng một nhãn trên 883 bài test. Càng cao càng giống nhau."
    )

    # Tỉ lệ bất đồng theo nhãn thật
    g = (
        df.groupby("True_Label")
        .agg(n=("ID", "size"), dis=("unanimous", lambda s: int((s == 0).sum())))
        .reindex(LABELS)
    )
    g["rate"] = g["dis"] / g["n"] * 100
    g = g.sort_values("rate", ascending=False)
    st.markdown('<div class="nc-section-title">Nhãn nào gây bất đồng nhiều nhất?</div>', unsafe_allow_html=True)
    hbar_rows(
        [(f"{class_icon(i)} {i}", int(r.dis), float(r.rate)) for i, r in g.iterrows()],
        value_fmt=lambda x: f"{int(x)} ca",
    )
    st.caption(
        "Thanh dài theo số ca bất đồng; phần trăm là tỷ lệ ca bất đồng trong tổng số bài của nhãn đó."
    )

    st.markdown('<div class="nc-section-title">Danh sách ca bất đồng</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    with c1:
        filter_label = st.selectbox(
            "Lọc theo nhãn thật",
            options=["Tất cả"] + LABELS,
            key="dis_filter_label",
        )
    with c2:
        st.caption(
            "Cột NB / LR / SVM / MLP là nhãn từng mô hình dự đoán. "
            "“Đúng” = số mô hình dự đoán đúng nhãn thật."
        )

    dis = df[df["n_distinct_predictions"] > 1].copy()
    if filter_label != "Tất cả":
        dis = dis[dis["True_Label"] == filter_label]
    dis = dis.sort_values(["n_correct", "n_distinct_predictions"], ascending=[True, False]).reset_index(drop=True)

    if dis.empty:
        st.info("Không có ca bất đồng nào với bộ lọc hiện tại.")
        return

    show = pd.DataFrame(
        {
            "Tiêu đề": dis["Title"].str.slice(0, 92),
            "Nhãn thật": dis["True_Label"],
            "NB": dis["pred_naive_bayes"],
            "LR": dis["pred_logistic_regression"],
            "SVM": dis["pred_svm"],
            "MLP": dis["pred_mlp"],
            "Đúng": dis["n_correct"].astype(str) + "/4",
        }
    )
    st.dataframe(show, width="stretch", hide_index=True, height=330)

    choice = st.selectbox(
        "Chọn một ca để xem xác suất 8 lớp của 4 mô hình",
        options=list(range(len(dis))),
        format_func=lambda i: (
            f"{dis.loc[i, 'n_correct']}/4 đúng · {class_icon(dis.loc[i, 'True_Label'])} "
            f"{dis.loc[i, 'True_Label']} · {dis.loc[i, 'Title'][:70]}"
        ),
        key="dis_case_choice",
    )
    row = dis.loc[choice]
    row_idx = int(row["_row"])
    st.markdown(
        f"<div class='nc-note' style='margin-top:10px;'>"
        f"<b>{esc(row['Title'])}</b><br>"
        f"Nhãn thật: {class_icon(row['True_Label'])} <b>{esc(row['True_Label'])}</b> · "
        f"Nguồn: {esc(str(row['Source']))} · "
        f"{int(row['n_distinct_predictions'])} nhãn khác nhau được dự đoán · "
        f"{int(row['n_correct'])}/4 mô hình đúng."
        "</div>",
        unsafe_allow_html=True,
    )

    # Thẻ dự đoán của 4 mô hình
    card_cols = st.columns(4)
    for col, mid in zip(card_cols, MODEL_IDS):
        info = MODEL_INFO[mid]
        ok = bool(int(row[f"correct_{mid}"]))
        with col:
            st.markdown(
                f'<div class="nc-model-card" style="border-color:'
                f'{"rgba(64,217,154,0.55)" if ok else "rgba(240,100,121,0.5)"};">'
                f'<span class="icon">{info["icon"]}</span><b>{esc(info["name"])}</b>'
                f'<small>Dự đoán: <b>{class_icon(row[f"pred_{mid}"])} {esc(row[f"pred_{mid}"])}</b></small>'
                f'<small>Độ tin cậy: {float(row[f"conf_{mid}"]) * 100:.1f}%</small>'
                f'<span class="acc">{"✓ đúng" if ok else "✗ sai"}</span>'
                "</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div class="nc-section-title">Xác suất 8 lớp cho ca đang chọn</div>', unsafe_allow_html=True)
    case_probs = {mid: probs_by_model[mid][row_idx] for mid in MODEL_IDS}
    st.markdown(probability_matrix_html(case_probs, highlight_label=row["True_Label"]), unsafe_allow_html=True)
    st.caption("Vàng = xác suất cao nhất trong cột (dự đoán của mô hình). Hàng có nền vàng nhạt là nhãn thật.")

    with st.expander("Nội dung bài báo (trích 600 ký tự)"):
        st.write(row["Content_Snippet"])
    with st.expander("Vì sao các mô hình khác nhau?"):
        st.markdown(
            "- Các cặp nhầm lẫn lớn nhất thường là **Kinh tế ↔ Công nghệ** và **Kinh tế → Du lịch** (xem Confusion Matrix).<br>"
            "- Mô hình tuyến tính (NB/LR/SVM) chỉ nhìn từng token TF-IDF; MLP có thể học tương tác phi tuyến giữa các token.<br>"
            "- Một số bài có tiêu đề/nội dung giao thoa: cùng lúc chứa từ khóa của nhiều chủ đề.<br>"
            "- Xác suất của cùng một bài có thể khác nhau giữa các mô hình — hãy xem bảng 8 lớp phía trên.",
            unsafe_allow_html=True,
        )


# ======================================================================
# Thống kê dữ liệu
# ======================================================================
def page_stats():
    ds = get_json_file("dataset_stats.json")
    hero(
        "Thống kê <b>dữ liệu</b>",
        "Cái nhìn thật về bộ dữ liệu đã dùng để huấn luyện và đánh giá 4 mô hình.",
        ["5.898 bài báo", "8 chủ đề", "5 nguồn báo", "TF-IDF 10.000 chiều"],
    )
    stat_cards(
        [
            (fmt_int(ds["n_articles"]), "bài báo", "sau audit nhãn và khử trùng"),
            (str(ds["n_labels"]), "chủ đề", "phân loại đa lớp"),
            (str(ds["n_sources"]), "nguồn báo", "VnExpress · Tuổi Trẻ · Thanh Niên · Dân Trí · VietnamNet"),
            (fmt_int(ds["n_features"]), "đặc trưng TF-IDF", "1–2 gram · min_df = 2"),
        ]
    )

    st.markdown('<div class="nc-section-title">Phân chia tập dữ liệu</div>', unsafe_allow_html=True)
    sc = ds["split_counts"]
    stat_cards(
        [
            (fmt_int(sc.get("train", 0)), "train", "70% — dùng để fit"),
            (fmt_int(sc.get("val", 0)), "validation", "15% — chọn siêu tham số"),
            (fmt_int(sc.get("test", 0)), "test", "15% — đánh giá cuối, giữ kín"),
            (f"{ds['mean_tokens']:.0f}", "token / bài (trung bình)", f"median {ds['median_tokens']:.0f} · max {fmt_int(ds['max_tokens'])}"),
        ]
    )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown('<div class="nc-section-title">Phân bố nhãn</div>', unsafe_allow_html=True)
        counts = ds["label_counts"]
        total = sum(counts.values())
        items = [
            (f"{class_icon(label)} {label}", int(counts[label]), 100 * counts[label] / total)
            for label in sorted(counts, key=lambda l: -counts[l])
        ]
        hbar_rows(items, value_fmt=lambda x: fmt_int(x))
        st.caption("Số bài mỗi chuyên mục; chênh lệch không quá lớn (imbalance ratio 1,22).")
    with right:
        st.markdown('<div class="nc-section-title">Phân bố nguồn báo</div>', unsafe_allow_html=True)
        src = ds["source_counts"]
        items = [
            (label, int(v), 100 * v / total)
            for label, v in sorted(src.items(), key=lambda kv: -kv[1])
        ]
        hbar_rows(items, value_fmt=lambda x: fmt_int(x))
        st.caption("VietnamNet chiếm tỷ trọng lớn nhất; cần lưu ý khi phân tích lỗi theo nguồn.")

    top_terms = get_top_terms()
    if top_terms is not None:
        st.markdown('<div class="nc-section-title">Từ khóa đặc trưng theo nhãn (chi-square)</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for idx, label in enumerate(LABELS):
            if label not in top_terms.columns:
                continue
            words = [str(w) for w in top_terms[label].dropna().head(8).tolist()]
            chips = "".join(f'<span class="nc-chip">{esc(w)}</span>' for w in words)
            with cols[idx % 2]:
                st.markdown(
                    f'<div class="nc-card" style="padding:13px 15px;margin-bottom:8px;">'
                    f'<div style="margin-bottom:7px;">{class_icon(label)} <b>{esc(label)}</b></div>'
                    f"{chips}</div>",
                    unsafe_allow_html=True,
                )
        st.caption(
            "Các từ có điểm chi-square cao nhất cho từng nhãn — cho thấy mỗi chuyên mục có đặc trưng từ vựng riêng."
        )


# ======================================================================
# Lịch sử
# ======================================================================
def page_history():
    history = st.session_state.get("history", [])
    hero(
        "Lịch sử <b>phân loại</b>",
        "Các dự đoán trong phiên làm việc hiện tại. Tải lại trang, lịch sử sẽ được làm mới.",
        ["Lưu trong phiên", "Tìm kiếm", "Lọc nhãn", "Tải CSV"],
    )
    if not history:
        st.markdown(
            '<div class="nc-empty">Chưa có lượt phân loại nào. Hãy sang '
            "<b>Dashboard</b>, dán một bài báo hoặc nhập link rồi phân loại.</div>",
            unsafe_allow_html=True,
        )
        return

    hdf = pd.DataFrame(history)
    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1:
        q = st.text_input("Tìm theo tiêu đề", key="history_search", placeholder="Nhập từ khóa…")
    with c2:
        label_filter = st.selectbox("Lọc chủ đề", options=["Tất cả"] + LABELS, key="history_label")
    with c3:
        model_filter = st.selectbox(
            "Lọc mô hình",
            options=["Tất cả"] + sorted(hdf["model"].dropna().unique().tolist()),
            key="history_model",
        )

    view = hdf.copy()
    if q.strip():
        view = view[view["title"].str.contains(q.strip(), case=False, na=False)]
    if label_filter != "Tất cả":
        view = view[view["label"] == label_filter]
    if model_filter != "Tất cả":
        view = view[view["model"] == model_filter]

    show = view[["time", "title", "source", "model", "label", "confidence", "inference_ms"]].copy()
    show.columns = ["Thời gian", "Tiêu đề", "Nguồn", "Mô hình", "Chủ đề", "Tin cậy (%)", "Suy luận (ms)"]
    show["Tiêu đề"] = show["Tiêu đề"].str.slice(0, 100)
    st.dataframe(show, width="stretch", hide_index=True, height=360)
    st.caption(f"{len(view)} / {len(hdf)} bản ghi.")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button(
            "⬇ Tải lịch sử CSV",
            data=hdf.to_csv(index=False).encode("utf-8-sig"),
            file_name="news_classifier_history.csv",
            mime="text/csv",
            key="download_history",
            width="stretch",
        )
    with c2:
        if st.button("🧹 Xóa lịch sử phiên", key="clear_history", width="stretch"):
            st.session_state.history = []
            st.rerun()


# ======================================================================
# Giới thiệu
# ======================================================================
def page_about():
    hero(
        "Giới thiệu <b>News Classifier</b>",
        "Một demo phân loại tin tức tiếng Việt bằng Machine Learning và Deep Learning — không dùng dữ liệu mô phỏng.",
        ["4 mô hình", "8 chủ đề", "5.898 bài báo", "Streamlit"],
    )
    st.markdown(
        """
        <div class="nc-card">
          <h3>Bài toán</h3>
          <p>Cho một bài báo tiếng Việt, dự đoán bài đó thuộc chuyên mục nào trong 8 nhãn:
          Công nghệ, Du lịch, Giáo dục, Kinh tế, Pháp luật, Sức khỏe, Thế giới, Thể thao.
          Dữ liệu gồm 5.898 bài từ 5 báo điện tử, được chia canonical 70/15/15
          (4.129 train / 886 validation / 883 test) theo nhóm Leakage_Group.</p>
        </div>
        <div class="nc-card">
          <h3>Pipeline</h3>
          <p><b>Thu thập</b> → <b>làm sạch lớp trình bày</b> → <b>tiền xử lý</b> (underthesea,
          lowercase, stopwords) → <b>TF-IDF 10.000 đặc trưng</b> (1–2 gram, min_df = 2, fit trên train)
          → <b>4 mô hình</b> → <b>đánh giá trên 883 bài test</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = get_metrics().sort_values("f1_macro", ascending=False)
    st.markdown('<div class="nc-section-title">4 mô hình trong app</div>', unsafe_allow_html=True)
    render_model_cards(metrics, selected=None)
    st.markdown(_metrics_table_html(metrics), unsafe_allow_html=True)
    st.caption(
        "SVM dùng bản LinearSVC + sigmoid calibration (CV = 5) để có xác suất; "
        "các chỉ số của SVM trong bảng là của bản calibrated này. "
        "MLP là mô hình có Accuracy và F1-macro cao nhất trên tập test 883 bài."
    )

    st.markdown(
        """
        <div class="nc-card" style="margin-top:14px;">
          <h3>Lưu ý sử dụng</h3>
          <p>Đây là ứng dụng demo phục vụ học tập và báo cáo đồ án NLP. Dữ liệu được thu thập
          từ các báo điện tử công khai, chỉ dùng cho nghiên cứu nội bộ, không dùng cho mục đích
          thương mại. Không nên xem kết quả dự đoán là chân lý tuyệt đối: mô hình vẫn nhầm lẫn
          giữa các chủ đề giao thoa như Kinh tế – Công nghệ.</p>
          <p class="nc-note">Giao diện lấy cảm hứng từ bản mẫu <i>News Classifier.html</i>;
          toàn bộ số liệu, xác suất và dự đoán trong app là dữ liệu thật của 4 mô hình.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ======================================================================
# Khởi tạo state + main
# ======================================================================
def init_state():
    for key, value in {
        "page": "dashboard",
        "last_analysis": None,
        "history": [],
        "input_title": "",
        "input_content": "",
        "url_input": "",
    }.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main():
    inject_css()
    init_state()
    render_sidebar()

    page = st.session_state.page
    if page == "dashboard":
        page_dashboard()
    elif page == "compare":
        page_compare()
    elif page == "disagreement":
        page_disagreement()
    elif page == "stats":
        page_stats()
    elif page == "history":
        page_history()
    elif page == "about":
        page_about()
    else:
        page_dashboard()


if __name__ == "__main__":
    main()
