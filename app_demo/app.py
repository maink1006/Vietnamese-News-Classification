"""News Classifier — Streamlit demo cho đồ án phân loại tin tức tiếng Việt.

Chạy (từ thư mục app_demo):
    ../.venv/bin/streamlit run app.py

Toàn bộ số liệu, dự đoán và xác suất là dữ liệu thật của 4 mô hình.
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

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
RESULTS = APP_DIR / "results"

st.set_page_config(
    page_title="News Classifier — Phân loại tin tức tiếng Việt",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASS_COLORS = {
    "Công nghệ": "#5BB8FF",
    "Du lịch": "#F2B94B",
    "Giáo dục": "#B89BFF",
    "Kinh tế": "#40D99A",
    "Pháp luật": "#F06479",
    "Sức khỏe": "#FF8F8F",
    "Thế giới": "#6EC6FF",
    "Thể thao": "#FFC857",
}

_CLASS_SVG = {
    "Công nghệ": '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M2 20h20"/>',
    "Du lịch": '<rect x="4" y="7" width="16" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2"/>',
    "Giáo dục": '<path d="M2 9l10-5 10 5-10 5-10-5z"/><path d="M6 12v5c0 1.5 3 3 6 3s6-1.5 6-3v-5"/>',
    "Kinh tế": '<path d="M4 19V5M4 19h16"/><path d="M7 15l4-4 3 2 5-6"/>',
    "Pháp luật": '<path d="M12 3v18M5 6h14M6 6l-3 7h6L6 6zM18 6l-3 7h6l-3-7z"/>',
    "Sức khỏe": '<path d="M20.8 5.6a5.5 5.5 0 0 0-7.8 0L12 6.6l-1-1a5.5 5.5 0 0 0-7.8 7.8L12 22l8.8-8.6a5.5 5.5 0 0 0 0-7.8z"/>',
    "Thế giới": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/>',
    "Thể thao": '<path d="M8 4h8v4a4 4 0 0 1-8 0V4z"/><path d="M8 6H5a3 3 0 0 0 3 3M16 6h3a3 3 0 0 1-3 3M12 12v5M8 21h8M9 17h6"/>',
}


def class_badge(label: str, size: int = 24) -> str:
    """Badge SVG đơn sắc theo màu chuyên mục (thay emoji trong thẻ kết quả)."""
    color = CLASS_COLORS.get(label, "#A34BFF")
    paths = _CLASS_SVG.get(
        label,
        '<circle cx="12" cy="12" r="9"/><path d="M8 12h8M12 8v8"/>',
    )
    return (
        f'<span class="nc-class-badge" style="--nc-class:{color};width:{size}px;height:{size}px;" '
        'aria-hidden="true">'
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f"{paths}</svg></span>"
    )


# Import parser của bước 4; app chỉ dùng cho tính năng dán link.
sys.path.insert(0, str(PROJECT_ROOT / "crawl"))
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
def get_sample_links():
    path = RESULTS / "sample_links.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_explanation(model_id: str, processed: str):
    return predictor.explain_prediction(model_id, processed)


@st.cache_data(show_spinner=False)
def get_top_terms():
    path = PROJECT_ROOT / "outputs" / "eda" / "statistics" / "10_chi2_top_terms.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig", index_col=0)


# ======================================================================
# CSS / thành phần HTML nhỏ
# ======================================================================
def inject_css():
    css = (APP_DIR / "assets" / "style.css").read_text(encoding="utf-8")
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


def stat_cards(items, cols: int = 4):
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
    cls = "nc-stats nc-stats-3" if cols == 3 else "nc-stats"
    st.markdown(f'<div class="{cls}">{"".join(cells)}</div>', unsafe_allow_html=True)


def hbar_rows(
    items,
    value_fmt=lambda x: x,
    max_value: float | None = None,
    raw_label: bool = False,
):
    """items: list of (label, count, pct) — vẽ các thanh ngang đơn giản.

    max_value: dùng chung thang đo (ví dụ tổng số bài) thay vì tự scale
    theo giá trị lớn nhất của riêng từng biểu đồ.
    raw_label: đặt True khi caller đã tự escape text và chèn SVG badge.
    """
    max_count = max_value if max_value is not None else (max((x[1] for x in items), default=1) or 1)
    rows = []
    for label, count, pct in items:
        width = max(0.5, count / max_count * 100)
        label_html = str(label) if raw_label else esc(str(label))
        rows.append(
            '<div class="nc-prob-row nc-hbar-row">'
            f'<div class="nc-prob-name">{label_html}</div>'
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
            f'<div class="nc-prob-name">{class_badge(LABELS[i], 17)} {esc(LABELS[i])}</div>'
            f'<div class="nc-prob-track"><div class="nc-prob-fill" style="width:{max(0.5, pct):.2f}%"></div></div>'
            f'<div class="nc-prob-val">{pct:.2f}%</div>'
            "</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_label_card(result: dict, subtitle: str = "Tin tức thuộc về"):
    label = result["label"]
    order = np.argsort(result["probabilities"])[::-1]
    second_idx = int(order[1])
    gap = float(result["probabilities"][order[0]] - result["probabilities"][second_idx])
    card = (
        '<div class="nc-result-card">'
        f'<div class="nc-result-eyebrow">{esc(subtitle)}</div>'
        f'<div class="nc-result-icon">{class_badge(label, 56)}</div>'
        f'<div class="nc-result-big">{esc(label)}</div>'
        '<div class="nc-result-eyebrow">Độ tin cậy</div>'
        f'<div class="nc-result-conf">{result["confidence"] * 100:.2f}%</div>'
        f'<div class="nc-result-meta">{esc(result["model_name"])}<br>'
        f'Suy luận mô hình {result["inference_ms"]:.2f} ms</div>'
        '<div class="nc-result-meta" style="margin-top:12px;">'
        f'Nhãn gần nhất: {class_badge(LABELS[second_idx], 17)} {esc(LABELS[second_idx])}<br>'
        f'Khoảng cách top 1–2: {gap * 100:.2f} điểm %</div>'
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
        f"<th>{esc(MODEL_INFO[mid]['name'])}</th>"
        for mid in model_ids
    )
    rows = [f"<tr><th>Lớp</th>{head}</tr>"]
    for j, label in enumerate(LABELS):
        is_true = label == highlight_label
        row_cls = ' style="background:rgba(242,185,75,0.12);"' if is_true else ""
        true_tag = (
            ' <span class="nc-tag gold" style="margin-left:6px;padding:1px 6px;font-size:10px;">nhãn thật</span>'
            if is_true
            else ""
        )
        cells = []
        for mid in model_ids:
            pct = probs_by_model[mid][j] * 100
            cls = "best" if j == best_idx[mid] else ""
            cells.append(
                f'<td class="num {cls}">{pct:.1f}%</td>'
            )
        rows.append(
            f"<tr{row_cls}><td>{class_badge(label, 17)} {esc(label)}{true_tag}</td>{''.join(cells)}</tr>"
        )
    return f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>'


def _display_term(term: str) -> str:
    return str(term).replace("_", " ")


def render_probability_note(probs: np.ndarray):
    """Ghi chú độ chắc chắn / độ bất định của phân bố xác suất."""
    order = np.argsort(probs)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    gap = float(probs[top1] - probs[top2])
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    entropy = float(-(clipped * np.log(clipped)).sum() / np.log(len(LABELS)))
    if entropy < 0.35:
        level = "Thấp"
    elif entropy < 0.65:
        level = "Trung bình"
    else:
        level = "Cao"
    st.markdown(
        f'<div class="nc-margin-note">'
        f'Độ bất định (entropy chuẩn hoá): <b>{entropy:.2f}</b> — {level}.'
        "</div>",
        unsafe_allow_html=True,
    )
    return gap, entropy, level


def highlight_terms_html(exp: dict, raw_text: str) -> str:
    """Tô màu các token ủng hộ / kéo xuống trực tiếp trong văn bản gốc."""
    import re

    positives = [str(t["term"]).replace("_", " ") for t in exp.get("positive", [])]
    negatives = [str(t["term"]).replace("_", " ") for t in exp.get("negative", [])]
    tone_by_term = {t.lower(): "pos" for t in positives if len(t.strip()) > 1}
    for t in negatives:
        if len(t.strip()) > 1:
            tone_by_term.setdefault(t.lower(), "neg")
    if not tone_by_term or not raw_text:
        return f'<div class="nc-highlight-box">{esc(raw_text or "")}</div>'
    terms = sorted(tone_by_term, key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)",
        re.IGNORECASE,
    )
    out, last = [], 0
    for match in pattern.finditer(raw_text):
        out.append(esc(raw_text[last:match.start()]))
        tone = tone_by_term.get(match.group(0).lower(), "pos")
        out.append(f'<mark class="nc-hl {tone}">{esc(match.group(0))}</mark>')
        last = match.end()
    out.append(esc(raw_text[last:]))
    return f'<div class="nc-highlight-box">{"".join(out)}</div>'


def _contribution_rows(items: list[dict], max_abs: float, tone: str) -> str:
    if not items:
        return '<div class="nc-explain-empty">Không có token nổi bật theo hướng này.</div>'
    rows = []
    for item in items:
        value = float(item["contribution"])
        width = max(1.0, abs(value) / max_abs * 100) if max_abs > 0 else 0.0
        rows.append(
            '<div class="nc-explain-row">'
            f'<div class="nc-explain-term">{esc(_display_term(item["term"]))}</div>'
            f'<div class="nc-explain-track"><div class="nc-explain-fill {tone}" style="width:{width:.1f}%"></div></div>'
            f'<div class="nc-explain-score">{value:+.3f}</div>'
            "</div>"
        )
    return "".join(rows)


def render_explanation(exp: dict, raw_text: str | None = None):
    """Biểu đồ token ủng hộ / kéo xuống nhãn dự đoán của một model."""
    pred = exp["predicted_label"]
    second = exp["second_label"]
    mid = exp["model_id"]
    st.markdown(
        f'<div class="nc-section-title">Vì sao mô hình dự đoán '
        f'<span style="color:var(--nc-gold);">{class_badge(pred, 22)} {esc(pred)}</span>?</div>',
        unsafe_allow_html=True,
    )
    pos_title = f"Ủng hộ <b>{esc(pred)}</b> hơn <b>{esc(second)}</b>"
    neg_title = f"Ủng hộ <b>{esc(second)}</b> hơn <b>{esc(pred)}</b>"
    st.markdown(
        '<div class="nc-explain-lead">Điểm đóng góp của từng token sau TF-IDF. '
        "Điểm càng lớn càng ảnh hưởng; đây là giải thích tương đối theo mô hình, không phải quan hệ nhân quả."
        "</div>",
        unsafe_allow_html=True,
    )

    pos = exp["positive"]
    neg = exp["negative"]
    max_pos = max((abs(float(x["contribution"])) for x in pos), default=1.0)
    max_neg = max((abs(float(x["contribution"])) for x in neg), default=1.0)
    st.markdown(
        '<div class="nc-explain-grid">'
        '<div class="nc-explain-col pos">'
        f"<h4>↑ {pos_title}</h4>{_contribution_rows(pos, max_pos, 'pos')}"
        "</div>"
        '<div class="nc-explain-col neg">'
        f"<h4>↓ {neg_title}</h4>{_contribution_rows(neg, max_neg, 'neg')}"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Cách tính: {exp['method']}")
    if raw_text:
        with st.expander("Token ảnh hưởng được tô trực tiếp trên văn bản gốc", expanded=True):
            st.markdown(highlight_terms_html(exp, raw_text), unsafe_allow_html=True)
            st.caption(
                "Xanh: ủng hộ nhãn dự đoán hơn nhãn gần nhất; đỏ: ngược lại. "
                "Màu chỉ áp dụng cho các token nằm trong top đóng góp."
            )


def render_input_profile(state: dict):
    """Thống kê và token TF-IDF nổi bật của bài vừa nhập."""
    raw = f"{state.get('title', '')} {state.get('content', '')}".strip()
    tokens = state.get("processed", "").split()
    n_tokens = len(tokens)
    n_unique = len(set(tokens))
    st.markdown('<div class="nc-section-title">Dữ liệu đầu vào</div>', unsafe_allow_html=True)
    stat_cards(
        [
            (fmt_int(len(raw)), "ký tự đầu vào", "gồm tiêu đề + nội dung"),
            (fmt_int(n_tokens), "token sau tiền xử lý", "đã bỏ markup, dấu câu, stopwords"),
            (
                fmt_int(n_unique),
                "token duy nhất",
                f"{(1 - n_unique / n_tokens) * 100:.1f}% lặp lại" if n_tokens else "—",
            ),
        ],
        cols=3,
    )
    terms = predictor.top_tfidf_terms(state["processed"], k=8)
    if terms:
        chips = "".join(
            f'<span class="nc-chip">{esc(_display_term(t["term"]))}</span>' for t in terms
        )
        st.markdown(
            '<div class="nc-note">Top token / cụm từ theo trọng số TF-IDF trong bài:</div>'
            f'<div class="nc-tfidf-chips">{chips}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("Không có token TF-IDF nổi bật cho văn bản này.")


def render_model_cards(metrics: pd.DataFrame, selected: str | None = None):
    acc = metrics.set_index("model_id")["accuracy"].to_dict()
    cards = []
    for mid in MODEL_IDS:
        info = MODEL_INFO[mid]
        on = "on" if selected == mid else ""
        cards.append(
            f'<div class="nc-model-card {on}">'
            f'<b>{esc(info["name"])}</b>'
            f'<small>{esc(info["kind"])} · Acc {acc.get(mid, 0) * 100:.2f}%</small>'
            f'<small>{esc(info["description"])}</small>'
            "</div>"
        )
    st.markdown(f'<div class="nc-model-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


# ======================================================================
# Sidebar / navigation
# ======================================================================
PAGE_LABELS = {
    "dashboard": "Phân loại",
    "history": "Lịch sử",
    "about": "Giới thiệu",
}


def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="nc-side-brand">News<b>Classifier</b></div>',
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
            '<div class="nc-side-foot">Đồ án NLP · UEH<br>'
            '<a href="https://github.com/maink1006/Vietnamese-News-Classification" '
            'target="_blank" style="color:var(--nc-gold);">GitHub · Vietnamese-News-Classification</a>'
            "</div>",
            unsafe_allow_html=True,
        )


# ======================================================================
# Dashboard — phân loại văn bản / link
# ======================================================================
MODEL_CHOICES = {
    "Naive Bayes": "naive_bayes",
    "Logistic Regression": "logistic_regression",
    "SVM": "svm",
    "MLP": "mlp",
    "So sánh tất cả": "all",
}
MODEL_ID_TO_CHOICE = {v: k for k, v in MODEL_CHOICES.items()}


def _fill_sample(i: int):
    samples = get_samples()
    if 0 <= i < len(samples):
        s = samples[i]
        st.session_state["input_title"] = s["title"]
        st.session_state["input_content"] = s["content"]
        st.session_state["sample_true_label"] = s["true_label"]
        st.session_state["last_analysis"] = None


def _on_text_changed():
    # Người dùng sửa nội dung mẫu → không còn đối chiếu nhãn gốc cũ.
    st.session_state["sample_true_label"] = None


def _clear_text_inputs():
    st.session_state["input_title"] = ""
    st.session_state["input_content"] = ""
    st.session_state["sample_true_label"] = None
    st.session_state["last_analysis"] = None


def _clear_url_input():
    st.session_state["url_input"] = ""
    st.session_state["last_analysis"] = None


def _fill_sample_link(i: int):
    links = get_sample_links()
    if 0 <= i < len(links):
        st.session_state["url_input"] = links[i]["url"]
        st.session_state["last_analysis"] = None


def _record_history(state: dict):
    """Ghi lịch sử theo từng mô hình + lưu batch để xem lại về sau."""
    now = datetime.now().strftime("%H:%M:%S · %d/%m/%Y")
    title = state.get("title") or (state.get("content", "")[:90] + "…")
    source = state.get("site") or "Văn bản"
    batch_seq = int(st.session_state.get("batch_seq", 0)) + 1
    st.session_state["batch_seq"] = batch_seq
    batch_id = f"#{batch_seq:03d}"
    state["batch_id"] = batch_id

    labels = [r["label"] for r in state["results"]]
    top_count = Counter(labels).most_common(1)[0][1]
    if len(labels) == 1:
        agreement = "—"
    elif top_count == len(labels):
        agreement = f"{top_count}/{len(labels)} đồng thuận"
    else:
        agreement = f"{top_count}/{len(labels)} cùng nhãn"

    entries = []
    for r in state["results"]:
        entries.append(
            {
                "batch_id": batch_id,
                "time": now,
                "title": title,
                "source": source,
                "model": r["model_name"],
                "label": r["label"],
                "confidence": round(float(r["confidence"]) * 100, 2),
                "inference_ms": round(float(r["inference_ms"]), 2),
                "agreement": agreement,
                "true_label": state.get("true_label"),
            }
        )
    st.session_state.history = (entries + st.session_state.history)[:300]
    active_ids = {row.get("batch_id") for row in st.session_state.history if row.get("batch_id")}
    store = {
        k: v
        for k, v in st.session_state.get("analysis_store", {}).items()
        if k in active_ids
    }
    store[batch_id] = state
    st.session_state["analysis_store"] = store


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
            t_pre = time.perf_counter()
            processed = preprocess_document(title, content)
            preprocess_ms = (time.perf_counter() - t_pre) * 1000
            if not processed.strip():
                st.warning("Văn bản rỗng sau tiền xử lý. Hãy thử nội dung khác.")
                return
            if model_choice == "all":
                results = predictor.predict_all(processed)
            else:
                results = [predictor.predict_one(model_choice, processed)]
            vectorize_ms = float(results[0].get("vectorize_ms", 0.0))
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
        "preprocess_ms": round(preprocess_ms, 2),
        "vectorize_ms": round(vectorize_ms, 2),
        "timestamp": datetime.now().strftime("%H:%M:%S · %d/%m/%Y"),
        "site": None,
        "url": None,
        "true_label": st.session_state.get("sample_true_label"),
    }
    st.session_state.last_analysis = state
    st.session_state["scroll_pending"] = True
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
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return None
        host = parsed.netloc.lower().split(":")[0]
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

    try:
        resp = requests.get(url, headers=LINK_HEADERS, timeout=25)
    except requests.Timeout as exc:
        raise ValueError(
            "Hết thời gian tải trang (quá 25 giây). Hãy thử lại hoặc dán nội dung bài báo."
        ) from exc
    except requests.RequestException as exc:
        raise ValueError(f"Lỗi kết nối khi tải bài báo: {exc}") from exc

    if resp.status_code in (403, 429):
        raise ValueError(
            f"Máy chủ trả về HTTP {resp.status_code} (có thể đang chặn bot). "
            "Hãy thử link khác hoặc dán trực tiếp nội dung bài báo."
        )
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        raise ValueError(
            f"Máy chủ trả về HTTP {resp.status_code}. Hãy kiểm tra lại link."
        ) from exc

    try:
        article = parse_article(
            site,
            resp.text,
            url,
            {"Title": "", "Author": "", "Published_Date": None},
        )
    except Exception as exc:  # parser có thể lỗi nếu cấu trúc trang thay đổi
        raise ValueError(f"Không đọc được cấu trúc trang: {exc}") from exc
    title = (article.get("Title") or "").strip()
    content = (article.get("Content") or "").strip()
    if not content:
        raise ValueError(
            "Không tìm thấy nội dung bài báo trong trang "
            "(có thể cấu trúc trang đã thay đổi hoặc nội dung bị chặn)."
        )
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
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        st.error("Link phải bắt đầu bằng http:// hoặc https://.")
        return
    if _site_for_url(url) is None:
        st.error(
            "Chỉ hỗ trợ link của VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí và VietnamNet."
        )
        return
    try:
        t0 = time.perf_counter()
        with st.spinner("Đang tải bài báo và phân loại…"):
            t_fetch = time.perf_counter()
            article = fetch_article(url)
            fetch_ms = (time.perf_counter() - t_fetch) * 1000
            t_pre = time.perf_counter()
            processed = preprocess_document(article["title"], article["content"])
            preprocess_ms = (time.perf_counter() - t_pre) * 1000
            if not processed.strip():
                st.warning("Nội dung rỗng sau tiền xử lý.")
                return
            if model_choice == "all":
                results = predictor.predict_all(processed)
            else:
                results = [predictor.predict_one(model_choice, processed)]
            vectorize_ms = float(results[0].get("vectorize_ms", 0.0))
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
        "fetch_ms": round(fetch_ms, 2),
        "preprocess_ms": round(preprocess_ms, 2),
        "vectorize_ms": round(vectorize_ms, 2),
        "timestamp": datetime.now().strftime("%H:%M:%S · %d/%m/%Y"),
        "site": article["site"],
        "url": url,
        "true_label": None,
    }
    st.session_state.last_analysis = state
    st.session_state["scroll_pending"] = True
    _record_history(state)


def render_history_footer(state: dict):
    parts = [f'Phân tích lúc {esc(state.get("timestamp", ""))}']
    if state.get("fetch_ms") is not None:
        parts.append(f'Tải trang {state.get("fetch_ms", 0):.0f} ms')
    parts.append(f'Tiền xử lý {state.get("preprocess_ms", 0):.0f} ms')
    parts.append(f'Vector hóa TF-IDF {state.get("vectorize_ms", 0):.1f} ms')
    parts.append(f'Tổng thao tác {state.get("total_ms", 0):.0f} ms (có thể gồm nạp model lần đầu)')
    if state.get("site"):
        parts.append(f'Nguồn: {esc(state.get("site", ""))}')
    st.markdown(
        '<div class="nc-note" style="margin-top:8px;">'
        + " · ".join(parts)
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
            gap, entropy, level = render_probability_note(r["probabilities"])
    if r["confidence"] < 0.55 or entropy > 0.65:
        st.warning(
            f"Độ tin cậy thấp (top 1: {r['confidence'] * 100:.1f}%, entropy: {entropy:.2f}). "
            "Mô hình đang khá phân vân — nên xem kỹ các lớp gần nhất và token giải thích."
        )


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
    if max(r["confidence"] for r in results) < 0.55:
        st.warning(
            "Tất cả mô hình đều có độ tin cậy dưới 55% — kết quả có thể không đáng tin cậy."
        )

    rows = ["<tr><th>Mô hình</th><th>Dự đoán</th><th>Độ tin cậy</th><th class='num'>Suy luận (ms)</th></tr>"]
    for r in results:
        info = MODEL_INFO[r["model_id"]]
        rows.append(
            f'<tr><td><b>{esc(info["name"])}</b></td>'
            f"<td>{class_badge(r['label'], 17)} {esc(r['label'])}</td>"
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

    with st.expander("Xem xác suất dạng thanh cho từng mô hình"):
        tabs = st.tabs([MODEL_INFO[r["model_id"]]["name"] for r in results])
        for tab, r in zip(tabs, results):
            with tab:
                st.markdown(
                    f"**{r['model_name']}** — "
                    f"dự đoán **{r['label']}** ({r['confidence'] * 100:.2f}%)"
                )
                render_probability_bars(r["probabilities"])


def render_explanation_section(state: dict):
    """Giải thích dự đoán cho model đang chọn / cho model được chọn khi so sánh."""
    if state["model_choice"] == "all":
        explain_model = st.selectbox(
            "Chọn mô hình để xem giải thích dự đoán",
            options=MODEL_IDS,
            index=MODEL_IDS.index("mlp"),
            format_func=lambda m: MODEL_INFO[m]["name"],
            key="explain_model_all",
        )
        st.caption(
            f"Đang giải thích cho **{MODEL_INFO[explain_model]['name']}** trên chính bài vừa nhập."
        )
    else:
        explain_model = state["model_choice"]

    try:
        exp = get_explanation(explain_model, state["processed"])
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Chưa tạo được giải thích cho model này: {exc}")
        return
    raw_text = "\n".join(x for x in (state.get("title"), state.get("content")) if x)
    render_explanation(exp, raw_text=raw_text)


def _stale_reasons(state: dict, current_mode: str, current_model: str) -> list[str]:
    """Lý do kết quả đang hiển thị không còn khớp input/model hiện tại."""
    reasons: list[str] = []
    state_is_link = state.get("kind") == "link"
    current_is_link = current_mode == INPUT_MODES[1]
    if state_is_link != current_is_link:
        reasons.append("bạn đã đổi kiểu đầu vào")
    elif state_is_link:
        if (st.session_state.get("url_input") or "").strip() != state.get("url", ""):
            reasons.append("link đã thay đổi")
    else:
        if (st.session_state.get("input_title") or "").strip() != state.get("title", ""):
            reasons.append("tiêu đề đã thay đổi")
        if (st.session_state.get("input_content") or "").strip() != state.get("content", ""):
            reasons.append("nội dung đã thay đổi")
    if current_model != state.get("model_choice"):
        reasons.append("mô hình đang chọn đã thay đổi")
    return reasons


def render_analysis(state: dict):
    st.markdown('<div id="nc-result-anchor"></div>', unsafe_allow_html=True)
    st.markdown('<div class="nc-section-title">Kết quả phân tích</div>', unsafe_allow_html=True)
    if state.get("title"):
        st.markdown(
            f'<div style="font-weight:600; font-size:16px; margin-bottom:8px;">'
            f'{esc(state["title"])}</div>',
            unsafe_allow_html=True,
        )
    true_label = state.get("true_label")
    if true_label:
        if state.get("model_choice") == "all":
            n_correct = sum(r["label"] == true_label for r in state["results"])
            ok = n_correct == len(state["results"])
            text = f"{n_correct}/{len(state['results'])} mô hình đúng nhãn gốc ({true_label})"
        else:
            ok = state["results"][0]["label"] == true_label
            text = f"Đúng nhãn gốc ({true_label})" if ok else f"Sai nhãn gốc — nhãn gốc: {true_label}"
        badge_cls = "nc-tag ok" if ok else "nc-tag bad"
        st.markdown(
            f'<span class="{badge_cls}">{"✓ " if ok else "✗ "}{esc(text)}</span>',
            unsafe_allow_html=True,
        )
    n_tokens = len(state.get("processed", "").split())
    if n_tokens < 15:
        st.warning(
            f"Văn bản chỉ còn {n_tokens} token sau tiền xử lý — kết quả có thể kém ổn định."
        )
    _vietnamese_accents = "ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    if n_tokens >= 5 and not any(ch in state.get("content", "").lower() for ch in _vietnamese_accents):
        st.info(
            "Văn bản không có dấu tiếng Việt (có thể là tiếng Anh hoặc đã bỏ dấu). "
            "Mô hình được huấn luyện trên tin tức tiếng Việt nên kết quả có thể kém tin cậy."
        )
    if state.get("model_choice") == "all":
        render_all_result(state)
    else:
        render_single_result(state)

    render_explanation_section(state)
    render_input_profile(state)

    if state.get("kind") == "link":
        st.caption(f"Nguồn: {state.get('site', '')} · {state.get('url', '')}")
        with st.expander("Nội dung đã crawl"):
            st.write(state["content"][:5000])
    with st.expander("Văn bản sau tiền xử lý"):
        st.write(state["processed"][:8000])
    render_history_footer(state)

    if st.session_state.pop("scroll_pending", False):
        st.iframe(
            """
            <script>
            (function() {
              const doc = window.parent.document;
              const main = doc.querySelector('main');
              const anchor = doc.getElementById('nc-result-anchor');
              if (main && anchor) {
                const top = anchor.getBoundingClientRect().top + main.scrollTop - 12;
                main.scrollTo({top: top, behavior: 'smooth'});
              }
            })();
            </script>
            """,
            height=1,
        )


INPUT_MODES = ["📄 Dán văn bản", "🔗 Nhập link"]


def page_dashboard():
    hero(
        "News <b>Classifier</b>",
        "Dán một bài báo hoặc đường link, chọn mô hình và xem mô hình dựa vào đâu để ra nhãn.",
    )

    with st.container(border=True):
        st.markdown(
            '<div class="nc-section-title" style="font-size:20px; margin:0 0 6px;">Nhập dữ liệu</div>',
            unsafe_allow_html=True,
        )
        input_mode = st.segmented_control(
            "Kiểu đầu vào",
            options=INPUT_MODES,
            key="input_mode",
            label_visibility="collapsed",
            width="stretch",
        )
        input_mode = input_mode or INPUT_MODES[0]

        if input_mode == INPUT_MODES[1]:
            st.text_input(
                "Đường dẫn bài báo",
                key="url_input",
                placeholder="https://vnexpress.net/…",
            )
            st.caption(
                "Hỗ trợ 5 báo: VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí, VietnamNet. "
                "Nếu không tải được nội dung, hãy chuyển sang dán văn bản."
            )
            links = get_sample_links()
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            with h1:
                if links:
                    st.markdown('<div class="nc-note">Hoặc dùng thử link mẫu:</div>', unsafe_allow_html=True)
            with h2:
                st.button(
                    "🧹 Xóa link",
                    key="clear_url_btn",
                    on_click=_clear_url_input,
                    width="stretch",
                )
            if links:
                link_cols = st.columns(min(len(links), 5))
                for i, (col, link) in enumerate(zip(link_cols, links)):
                    with col:
                        st.button(
                            f"🔗 {link['site']}",
                            key=f"sample_link_{i}",
                            on_click=_fill_sample_link,
                            args=(i,),
                            width="stretch",
                        )
        else:
            st.text_input(
                "Tiêu đề (tùy chọn)",
                key="input_title",
                placeholder="Dán tiêu đề bài báo…",
                on_change=_on_text_changed,
            )
            st.text_area(
                "Nội dung bài báo",
                key="input_content",
                height=230,
                placeholder="Dán nội dung tin tức vào đây…",
                on_change=_on_text_changed,
            )
            n_chars = len(st.session_state.get("input_content", "") or "")
            st.markdown(
                f'<div class="nc-note" style="text-align:right;">{n_chars:,} ký tự</div>'.replace(
                    ",", "."
                ),
                unsafe_allow_html=True,
            )
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            with h1:
                st.markdown(
                    '<div class="nc-note">Hoặc dùng thử tin mẫu (8 chủ đề):</div>',
                    unsafe_allow_html=True,
                )
            with h2:
                st.button(
                    "Xóa nội dung",
                    key="clear_text_btn",
                    on_click=_clear_text_inputs,
                    width="stretch",
                )
            samples = get_samples()
            for start_i in range(0, len(samples), 4):
                sample_cols = st.columns(4)
                for col, idx in zip(sample_cols, range(start_i, min(start_i + 4, len(samples)))):
                    sample = samples[idx]
                    with col:
                        st.button(
                            f"{class_icon(sample['true_label'])} {sample['true_label']}",
                            key=f"sample_{idx}",
                            on_click=_fill_sample,
                            args=(idx,),
                            width="stretch",
                        )

        st.markdown(
            '<div class="nc-section-title" style="font-size:20px; margin:18px 0 4px;">Chọn mô hình</div>',
            unsafe_allow_html=True,
        )
        if st.session_state.get("model_pick") not in MODEL_CHOICES:
            st.session_state["model_pick"] = MODEL_ID_TO_CHOICE["mlp"]
        selected_label = st.pills(
            "Chọn mô hình",
            options=list(MODEL_CHOICES.keys()),
            key="model_pick",
            label_visibility="collapsed",
            width="stretch",
        )
        selected_model = MODEL_CHOICES.get(selected_label or "", "mlp")
        if selected_model == "all":
            st.caption("So sánh tất cả — chạy cả 4 mô hình trên cùng bài này.")

        analyze_clicked = st.button(
            "✨ Phân tích",
            type="primary",
            key="btn_analyze",
            width="stretch",
        )

    if analyze_clicked:
        if input_mode == INPUT_MODES[1]:
            _run_link_analysis(selected_model)
        else:
            _run_text_analysis(selected_model)

    last = st.session_state.get("last_analysis")
    if last:
        reasons = _stale_reasons(last, input_mode, selected_model)
        if reasons:
            st.warning(
                "Kết quả bên dưới là của lần phân tích trước. "
                "Các mục sau đã thay đổi: " + "; ".join(reasons) +
                '. Bấm "Phân tích" để cập nhật.'
            )
        render_analysis(last)
    else:
        st.markdown(
            '<div class="nc-empty">Dán văn bản hoặc đường link, chọn mô hình rồi bấm '
            "<b>Phân tích</b> để xem kết quả và giải thích.</div>",
            unsafe_allow_html=True,
        )


# ======================================================================
# So sánh mô hình
# ======================================================================
def _metrics_table_html(metrics: pd.DataFrame, n_test: int | None = None) -> str:
    if n_test is None:
        n_test = len(get_test_predictions())
    cols = [
        ("accuracy", "Accuracy", True),
        ("precision_macro", "Precision (macro)", True),
        ("recall_macro", "Recall (macro)", True),
        ("f1_macro", "F1 (macro)", True),
        ("f1_weighted", "F1 (weighted)", True),
        ("log_loss", "Log loss", False),
        ("inference_ms_test", f"Suy luận (ms/{n_test} bài)", False),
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
            elif key == "inference_ms_test":
                text = f"{val:.2f}"
            else:
                text = f"{val * 100:.2f}%"
            cls = "num best" if abs(val - best[key]) < 1e-12 else "num"
            cells.append(f'<td class="{cls}">{text}</td>')
        rows.append(
            f"<tr><td><b>{esc(info['name'])}</b></td>"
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

    base = (
        alt.Chart(long)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "metric_label:N",
                title=None,
                sort=["Accuracy", "Precision", "Recall", "F1"],
                axis=alt.Axis(
                    labelColor="#D7D8E8",
                    labelAngle=0,
                    labelAlign="center",
                    labelBaseline="top",
                    labelFontSize=12,
                    labelLimit=120,
                    labelPadding=6,
                    titlePadding=8,
                ),
            ),
            xOffset=alt.XOffset("model_name:N", sort=order),
            y=alt.Y(
                "value:Q",
                title="Giá trị",
                scale=alt.Scale(domain=[0, 1.0]),
                axis=alt.Axis(
                    format=".0%",
                    labelColor="#9294AC",
                    titleColor="#9294AC",
                    labelFontSize=11,
                    labelLimit=60,
                    labelPadding=6,
                    titlePadding=8,
                    gridColor="rgba(255,255,255,0.07)",
                ),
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
    )
    values = (
        alt.Chart(long)
        .mark_text(dy=-6, color="#F4F3F8", fontSize=9)
        .encode(
            x=alt.X("metric_label:N", sort=["Accuracy", "Precision", "Recall", "F1"]),
            xOffset=alt.XOffset("model_name:N", sort=order),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1.0])),
            text=alt.Text("value:Q", format=".1%"),
        )
    )
    chart = (
        alt.layer(base, values)
        .resolve_scale(x="shared", y="shared")
        .properties(
            height=365,
            background="rgba(0,0,0,0)",
            padding={"left": 10, "right": 16, "top": 8, "bottom": 10},
        )
        .configure_view(strokeWidth=0)
        .configure_axis(
            domainColor="rgba(255,255,255,0.12)",
            tickColor="rgba(255,255,255,0.12)",
        )
    )
    st.altair_chart(chart, width="stretch")


def page_compare(embedded: bool = False):
    metrics = get_metrics().copy()
    metrics["_order"] = metrics["model_id"].map({m: i for i, m in enumerate(MODEL_IDS)})
    metrics = metrics.sort_values("f1_macro", ascending=False).reset_index(drop=True)

    df_test = get_test_predictions()
    n_test = len(df_test)
    if not embedded:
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
    st.markdown(_metrics_table_html(metrics, n_test), unsafe_allow_html=True)
    st.caption(
        "Precision / Recall / F1 trong bảng là trung bình macro (mỗi lớp được tính đều). "
        "Màu vàng là giá trị tốt nhất của mỗi cột. SVM dùng bản LinearSVC + sigmoid calibration (CV = 5) để có xác suất. "
        "Log loss càng thấp càng tốt."
    )

    _model_metrics_chart(metrics)
    st.caption("Trục tung bắt đầu từ 0%; nhãn trên mỗi cột ghi giá trị phần trăm chính xác.")

    st.markdown('<div class="nc-section-title">2 · Thời gian suy luận</div>', unsafe_allow_html=True)
    time_df = get_metrics().sort_values("inference_ms_test").reset_index(drop=True)
    time_order = time_df["model_name"].tolist()
    time_colors = [
        MODEL_INFO[mid]["color"]
        for mid in time_df["model_id"].tolist()
    ]
    time_df["_time_label"] = time_df["inference_ms_test"].map(lambda v: f"{v:.2f} ms")
    time_max = float(time_df["inference_ms_test"].max())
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
                "inference_ms_test:Q",
                title=f"ms cho {n_test} bài",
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
                alt.Tooltip("inference_ms_test:Q", title=f"ms / {n_test} bài", format=".3f"),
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
            x=alt.X("inference_ms_test:Q"),
            text=alt.Text("_time_label:N"),
        )
    )
    time_chart = (
        alt.layer(time_bars, time_labels)
        .resolve_scale(x="shared", y="shared")
        .properties(
            height=220,
            background="rgba(0,0,0,0)",
            padding={"left": 10, "right": 16, "top": 8, "bottom": 8},
        )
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
        f"Nhanh nhất: **{fastest['model_name']}** ({fastest['inference_ms_test']:.2f} ms cho {n_test} bài) · "
        f"Chậm nhất: **{slowest['model_name']}** ({slowest['inference_ms_test']:.2f} ms). "
        "Đo median 5 lần sau 1 warm-up, chỉ gồm bước suy luận trên X_test TF-IDF "
        "(MLP có chuyển sparse → dense); không gồm tiền xử lý và TF-IDF transform. "
        "Số đo phụ thuộc phần cứng."
    )

    st.markdown('<div class="nc-section-title">3 · Confusion Matrix</div>', unsafe_allow_html=True)
    cm_model = st.selectbox(
        "Chọn mô hình để xem confusion matrix",
        options=MODEL_IDS,
        format_func=lambda m: MODEL_INFO[m]["name"],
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
        f"<th class=\"num\">{esc(MODEL_INFO[m]['name'])}</th>"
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
        rows.append(f"<tr><td>{class_badge(label, 17)} {esc(label)}</td>{''.join(cells)}</tr>")
    st.markdown(
        f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"F1-score từng lớp trên {n_test} bài test; vàng là mô hình tốt nhất cho lớp đó.")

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
        f"<th class='num'>{esc(MODEL_INFO[m]['short'])}</th>"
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
            f"<tr><td>{esc(MODEL_INFO[a]['name'])}</td>{''.join(cells)}</tr>"
        )
    return f'<div class="nc-table-wrap"><table class="nc-table">{"".join(rows)}</table></div>'


def _disagreement_table(dis: pd.DataFrame):
    """Bảng ca bất đồng có tô màu đúng/sai và cho bấm chọn trực tiếp."""
    model_cols = {"NB": "naive_bayes", "LR": "logistic_regression", "SVM": "svm", "MLP": "mlp"}
    display = pd.DataFrame(
        {
            "Tiêu đề": dis["Title"].str.slice(0, 92),
            "Nhãn thật": dis["True_Label"],
            **{col: dis[f"pred_{mid}"] for col, mid in model_cols.items()},
            "Đúng": dis["n_correct"].astype(str) + "/4",
        }
    )
    for col in model_cols:
        display[col] = [
            ("✓ " if pred == true else "✗ ") + str(pred)
            for pred, true in zip(display[col], display["Nhãn thật"])
        ]

    def _styles(data: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for i in data.index:
            for col in model_cols:
                ok = data.loc[i, col].startswith("✓ ")
                styles.loc[i, col] = (
                    "background-color: rgba(64,217,154,0.18); color: #bfffe4; font-weight: 600;"
                    if ok
                    else "background-color: rgba(240,100,121,0.18); color: #ffc8d1; font-weight: 600;"
                )
        return styles

    return display.style.apply(_styles, axis=None)


def _top_confusion_pairs(df: pd.DataFrame, k: int = 3) -> list[tuple[int, str, str]]:
    """Các cặp (nhãn thật → nhãn dự đoán) bị nhầm nhiều nhất, gộp cả 4 mô hình."""
    counts = Counter()
    for mid in MODEL_IDS:
        for true_label, pred_label in zip(df["True_Label"], df[f"pred_{mid}"]):
            if true_label != pred_label:
                counts[(str(true_label), str(pred_label))] += 1
    return [(int(n), a, b) for (a, b), n in counts.most_common(k)]


def page_disagreement(embedded: bool = False):
    df = get_test_predictions()
    summary = get_json_file("disagreement_summary.json")
    probs_by_model, _ = get_probabilities()

    if not embedded:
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
        f"Tỷ lệ hai mô hình dự đoán cùng một nhãn trên {summary['n_test']} bài test. Càng cao càng giống nhau."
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
        [(f"{class_badge(i, 17)} {esc(i)}", int(r.dis), float(r.rate)) for i, r in g.iterrows()],
        value_fmt=lambda x: f"{int(x)} ca",
        raw_label=True,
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

    event = st.dataframe(
        _disagreement_table(dis),
        width="stretch",
        hide_index=True,
        height=330,
        on_select="rerun",
        selection_mode="single-row",
        key="disagreement_table",
    )
    st.caption("Bấm vào ô chọn ở đầu dòng để xem chi tiết ca đó.")
    selected_rows = []
    if event is not None and getattr(event, "selection", None) is not None:
        selected_rows = list(event.selection.rows)
    choice = selected_rows[0] if selected_rows and selected_rows[0] < len(dis) else 0
    row = dis.loc[choice]
    row_idx = int(row["_row"])
    st.markdown(
        f"<div class='nc-note' style='margin-top:10px;'>"
        f"<b>{esc(row['Title'])}</b><br>"
        f"Nhãn thật: {class_badge(row['True_Label'], 16)} <b>{esc(row['True_Label'])}</b> · "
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
                f'<b>{esc(info["name"])}</b>'
                f'<small>Dự đoán: {class_badge(row[f"pred_{mid}"], 15)} <b>{esc(row[f"pred_{mid}"])}</b></small>'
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
        top_pairs_text = "; ".join(
            f"**{esc(a)} → {esc(b)}** ({n} ca)"
            for n, a, b in _top_confusion_pairs(df, k=3)
        )
        st.markdown(
            f"- Các cặp nhầm lẫn phổ biến nhất khi gộp cả 4 mô hình trên toàn tập test: {top_pairs_text}.<br>"
            "- Mô hình tuyến tính (NB/LR/SVM) chỉ nhìn từng token TF-IDF; MLP có thể học tương tác phi tuyến giữa các token.<br>"
            "- Một số bài có tiêu đề/nội dung giao thoa: cùng lúc chứa từ khóa của nhiều chủ đề.<br>"
            "- Xác suất của cùng một bài có thể khác nhau giữa các mô hình — hãy xem bảng 8 lớp phía trên.",
            unsafe_allow_html=True,
        )


# ======================================================================
# Thống kê dữ liệu
# ======================================================================
def page_stats(embedded: bool = False):
    ds = get_json_file("dataset_stats.json")
    if not embedded:
        hero(
            "Thống kê <b>dữ liệu</b>",
            "Cái nhìn thật về bộ dữ liệu đã dùng để huấn luyện và đánh giá 4 mô hình.",
            ["5.898 bài báo", "8 chủ đề", "5 nguồn báo", "TF-IDF 10.000 chiều"],
        )
    stat_cards(
        [
            (fmt_int(ds["n_articles"]), "bài báo", "sau audit nhãn và khử trùng"),
            (str(ds["n_labels"]), "chủ đề", "phân loại đa lớp"),
            (str(ds["n_sources"]), "nguồn báo", "5 báo điện tử"),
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
            (f"{class_badge(label, 17)} {esc(label)}", int(counts[label]), 100 * counts[label] / total)
            for label in sorted(counts, key=lambda l: -counts[l])
        ]
        hbar_rows(items, value_fmt=lambda x: fmt_int(x), max_value=total, raw_label=True)
        st.caption("Hai biểu đồ dùng chung thang 0–100% tổng số bài; chênh lệch nhãn không quá lớn (imbalance ratio 1,22).")
    with right:
        st.markdown('<div class="nc-section-title">Phân bố nguồn báo</div>', unsafe_allow_html=True)
        src = ds["source_counts"]
        items = [
            (label, int(v), 100 * v / total)
            for label, v in sorted(src.items(), key=lambda kv: -kv[1])
        ]
        hbar_rows(items, value_fmt=lambda x: fmt_int(x), max_value=total)
        st.caption("VietnamNet chiếm tỷ trọng lớn nhất; cần lưu ý khi phân tích lỗi theo nguồn.")

    top_terms = get_top_terms()
    if top_terms is not None:
        st.markdown('<div class="nc-section-title">Từ khóa đặc trưng theo nhãn (chi-square)</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for idx, label in enumerate(LABELS):
            if label not in top_terms.columns:
                continue
            words = [str(w) for w in top_terms[label].dropna().head(8).tolist()]
            chips = "".join(f'<span class="nc-chip">{esc(_display_term(w))}</span>' for w in words)
            with cols[idx % 2]:
                st.markdown(
                    f'<div class="nc-card" style="padding:13px 15px;margin-bottom:8px;">'
                    f'<div style="margin-bottom:7px;">{class_badge(label, 20)} <b>{esc(label)}</b></div>'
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
            "<b>Phân loại</b>, dán một bài báo hoặc nhập link rồi phân loại.</div>",
            unsafe_allow_html=True,
        )
        return

    hdf = pd.DataFrame(history)
    for col, default in [
        ("batch_id", ""),
        ("agreement", "—"),
        ("true_label", None),
    ]:
        if col not in hdf:
            hdf[col] = default

    batch_ids = [b for b in hdf["batch_id"].dropna().unique() if b]
    n_batches = len(batch_ids) or len(hdf)
    top_label = hdf["label"].mode().iloc[0] if not hdf["label"].empty else "—"
    avg_conf = float(hdf["confidence"].mean()) if not hdf.empty else 0.0
    stat_cards(
        [
            (fmt_int(n_batches), "lượt phân tích", "gộp 4 dòng cùng một lần so sánh"),
            (str(top_label), "chủ đề phổ biến", "trong lịch sử phiên"),
            (f"{avg_conf:.1f}%", "độ tin cậy trung bình", "tính trên các dòng lịch sử"),
            (str(hdf["label"].nunique()), "chủ đề đã gặp", f"{len(hdf)} dòng kết quả"),
        ]
    )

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

    show = view[
        ["batch_id", "time", "title", "source", "model", "label", "confidence", "agreement"]
    ].copy()
    show.columns = ["Lần", "Thời gian", "Tiêu đề", "Nguồn", "Mô hình", "Chủ đề", "Tin cậy (%)", "Nhóm"]
    show["Tiêu đề"] = show["Tiêu đề"].str.slice(0, 100)
    st.dataframe(show, width="stretch", hide_index=True, height=360)
    st.caption(f"{len(view)} / {len(hdf)} dòng. Các dòng cùng mã Lần thuộc cùng một lượt phân tích.")

    store = st.session_state.get("analysis_store", {})
    reopenable = [b for b in view["batch_id"].dropna().unique() if b in store]
    if reopenable:
        def _batch_label(bid: str) -> str:
            rows_b = view[view["batch_id"] == bid]
            title_b = rows_b["title"].iloc[0] if not rows_b.empty else ""
            agreement_b = rows_b["agreement"].iloc[0] if not rows_b.empty else "—"
            return f"{bid} · {title_b[:65]} · {agreement_b}"

        chosen_batch = st.selectbox(
            "Chọn lần phân tích để xem lại",
            options=reopenable,
            format_func=_batch_label,
            key="history_reopen_batch",
        )
        if st.button("↗ Xem lại chi tiết lần này", key="reopen_batch_btn"):
            saved = store[chosen_batch]
            st.session_state.last_analysis = saved
            if saved.get("kind") == "link":
                st.session_state["input_mode"] = INPUT_MODES[1]
                st.session_state["url_input"] = saved.get("url", "")
            else:
                st.session_state["input_mode"] = INPUT_MODES[0]
                st.session_state["input_title"] = saved.get("title", "")
                st.session_state["input_content"] = saved.get("content", "")
                st.session_state["sample_true_label"] = saved.get("true_label")
            st.session_state["model_pick"] = MODEL_ID_TO_CHOICE.get(
                saved.get("model_choice"), MODEL_ID_TO_CHOICE["mlp"]
            )
            st.session_state["scroll_pending"] = True
            st.session_state.page = "dashboard"
            st.rerun()

    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button(
            "⬇ Tải lịch sử CSV (đang lọc)",
            data=view.to_csv(index=False).encode("utf-8-sig"),
            file_name="news_classifier_history.csv",
            mime="text/csv",
            key="download_history",
            width="stretch",
        )
    with c2:
        if st.button("🧹 Xóa lịch sử phiên", key="clear_history", width="stretch"):
            st.session_state.history = []
            st.session_state.analysis_store = {}
            st.rerun()


# ======================================================================
# Giới thiệu
# ======================================================================
def render_about_overview():
    n_test = len(get_test_predictions())
    st.markdown(
        f"""
        <div class="nc-card">
          <h3>Bài toán</h3>
          <p>Cho một bài báo tiếng Việt, dự đoán bài đó thuộc chuyên mục nào trong 8 nhãn:
          Công nghệ, Du lịch, Giáo dục, Kinh tế, Pháp luật, Sức khỏe, Thế giới, Thể thao.
          Dữ liệu gồm 5.898 bài từ 5 báo điện tử, được chia canonical 70/15/15
          (4.129 train / 886 validation / {n_test} test) theo nhóm Leakage_Group.</p>
        </div>
        <div class="nc-card">
          <h3>Pipeline</h3>
          <p><b>Thu thập</b> → <b>làm sạch lớp trình bày</b> → <b>tiền xử lý</b> (underthesea,
          lowercase, stopwords) → <b>TF-IDF 10.000 đặc trưng</b> (1–2 gram, min_df = 2, fit trên train)
          → <b>4 mô hình</b> → <b>đánh giá trên {n_test} bài test</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = get_metrics().sort_values("f1_macro", ascending=False)
    st.markdown('<div class="nc-section-title">4 mô hình trong app</div>', unsafe_allow_html=True)
    render_model_cards(metrics, selected=None)
    st.caption(
        "SVM dùng bản LinearSVC + sigmoid calibration (CV = 5) để có xác suất. "
        "Chi tiết Accuracy / Precision / Recall / F1 nằm ở tab **So sánh mô hình**."
    )

    st.markdown(
        """
        <div class="nc-card" style="margin-top:14px;">
          <h3>Lưu ý sử dụng</h3>
          <p>Đây là ứng dụng demo phục vụ học tập và báo cáo đồ án NLP. Dữ liệu được thu thập
          từ các báo điện tử công khai, chỉ dùng cho nghiên cứu nội bộ, không dùng cho mục đích
          thương mại. Không nên xem kết quả dự đoán là chân lý tuyệt đối: mô hình vẫn nhầm lẫn
          giữa các chủ đề giao thoa như Kinh tế – Công nghệ.</p>
          <p class="nc-note">Đồ án NLP · Trường Công nghệ và Thiết kế UEH.<br>
          Mã nguồn: <a href="https://github.com/maink1006/Vietnamese-News-Classification"
          target="_blank" style="color:var(--nc-gold);">github.com/maink1006/Vietnamese-News-Classification</a>.
          Toàn bộ số liệu, xác suất và dự đoán trong app là dữ liệu thật của 4 mô hình.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_about():
    n_test = len(get_test_predictions())
    hero(
        "Giới thiệu <b>News Classifier</b>",
        "Tổng quan dự án, thống kê dữ liệu và kết quả đánh giá 4 mô hình.",
        ["4 mô hình", "8 chủ đề", "5.898 bài báo", f"{n_test} bài test"],
    )
    tabs = st.tabs(
        ["🏠 Tổng quan", "📊 Thống kê dữ liệu", "⚔️ So sánh mô hình", "🧩 Phân tích khác biệt"],
        key="about_tabs",
    )
    with tabs[0]:
        render_about_overview()
    with tabs[1]:
        page_stats(embedded=True)
    with tabs[2]:
        page_compare(embedded=True)
    with tabs[3]:
        page_disagreement(embedded=True)


# ======================================================================
# Khởi tạo state + main
# ======================================================================
def init_state():
    for key, value in {
        "page": "dashboard",
        "last_analysis": None,
        "history": [],
        "analysis_store": {},
        "batch_seq": 0,
        "sample_true_label": None,
        "scroll_pending": False,
        "input_mode": INPUT_MODES[0],
        "model_pick": MODEL_ID_TO_CHOICE["mlp"],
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
    elif page == "history":
        page_history()
    elif page == "about":
        page_about()
    else:
        # Trạng thái cũ (stats/compare/disagreement) sau khi gom vào Giới thiệu.
        st.session_state.page = "about"
        st.rerun()


if __name__ == "__main__":
    main()
