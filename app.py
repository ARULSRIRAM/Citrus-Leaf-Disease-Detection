import hashlib
import io
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from analysis_service import CitrusLeafAnalyzer


PROJECT_DIR = Path(__file__).resolve().parent
CLASSIFIER_CHECKPOINT = PROJECT_DIR / "runs/classification/best_model.pth"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_DIMENSION = 10000


st.set_page_config(
    page_title="Citrus Leaf Analysis",
    page_icon="🍋",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --canvas: #080d17;
        --panel: #101a2a;
        --panel-raised: #131f31;
        --line: #223149;
        --line-bright: #2b3c56;
        --ink: #edf4f7;
        --muted: #91a0b4;
        --leaf: #18c990;
        --leaf-deep: #0c775d;
        --citrus: #f2bd3f;
        --danger: #ef6674;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 50% -30%, rgba(22, 144, 112, .14), transparent 58%),
            linear-gradient(180deg, #0a101c 0%, var(--canvas) 48%, #080d17 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stAppViewContainer"] * { letter-spacing: 0 !important; }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] small {
        color: var(--ink);
    }
    [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
    [data-testid="stAppViewContainer"] input::placeholder { color: var(--muted) !important; }
    .main .block-container {
        max-width: 1240px;
        padding: 2.4rem 2rem 4.5rem;
    }
    h1, h2, h3, h4 {
        color: var(--ink);
        font-family: "Aptos Display", "Segoe UI", sans-serif;
        letter-spacing: 0 !important;
    }
    h1 { font-size: 2.2rem; line-height: 1.08; }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: var(--line) !important;
        background: linear-gradient(145deg, rgba(17, 27, 43, .96), rgba(13, 22, 36, .97));
        border-radius: 14px !important;
        box-shadow: 0 16px 42px rgba(0, 0, 0, .18);
    }
    [data-testid="stFileUploader"] section {
        border: 1px dashed #30415c;
        border-radius: 12px;
        background: #0c1524;
        min-height: 150px;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span { color: var(--ink) !important; }
    [data-testid="stFileUploader"] button {
        border: 1px solid #235844;
        background: rgba(17, 157, 113, .14);
        color: #57dfb0;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #087b5e, #0e9d73);
        border: 1px solid #17b989;
        color: #f2fffb;
        font-weight: 700;
        min-height: 2.8rem;
        box-shadow: 0 8px 24px rgba(7, 145, 103, .18);
    }
    div.stButton > button { border-radius: 8px; transition: filter .16s ease, transform .16s ease; }
    div.stButton > button:hover { filter: brightness(1.12); transform: translateY(-1px); }
    [data-testid="stMetric"] {
        border: 1px solid var(--line);
        border-radius: 10px;
        background: rgba(12, 21, 36, .72);
        padding: .8rem 1rem;
    }
    [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: .72rem; font-weight: 700; text-transform: uppercase; }
    [data-testid="stMetricValue"] { color: var(--ink) !important; font-size: 1.35rem; }
    [data-testid="stProgressBarTrack"] { background: #25344a !important; }
    [data-testid="stProgressBarTrack"] > div { background: var(--leaf) !important; }
    [data-testid="stAlert"] { border-radius: 9px; }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 10px;
        background: rgba(16, 26, 42, .72);
    }
    .hero { text-align: center; max-width: 810px; margin: 0 auto 1.6rem; }
    .hero-badge {
        display: inline-flex; align-items: center; gap: .5rem;
        border: 1px solid #174a41; border-radius: 999px;
        background: rgba(8, 113, 82, .17); color: #56d9af;
        padding: .42rem .85rem; font-size: .76rem; font-weight: 650;
    }
    .hero-title {
        margin: 1.05rem auto .75rem; max-width: 780px;
        color: #f3f7fb; font-size: 3.2rem;
        font-weight: 780; line-height: 1.04;
    }
    .accent-leaf { color: #20c894; }
    .accent-citrus { color: #f2bd3f; }
    .hero-copy { max-width: 650px; margin: 0 auto; color: #98a7bb; font-size: 1rem; line-height: 1.6; }
    .tech-chips { display: flex; justify-content: center; flex-wrap: wrap; gap: .48rem; margin: 1.2rem auto 0; }
    .tech-chip {
        border: 1px solid #1d2b40; border-radius: 999px; background: #101a29;
        color: #9eacc0; padding: .35rem .68rem; font-size: .68rem;
    }
    .upload-title { text-align: center; font-size: 1rem; font-weight: 700; margin: .1rem 0 1rem; }
    .upload-note { text-align: center; color: var(--muted); font-size: .75rem; margin-top: .2rem; }
    .page-kicker { color: #6e819c; font-size: .72rem; font-weight: 750; text-transform: uppercase; }
    .page-heading { color: var(--ink); font-size: 1.65rem; font-weight: 750; margin: .2rem 0 .2rem; }
    .panel-kicker { color: #7e90a9; font-size: .7rem; font-weight: 750; text-transform: uppercase; }
    .result-class { color: #ff6877; font-size: 1.6rem; line-height: 1.2; font-weight: 780; margin-top: .45rem; }
    .class-tag { display: inline-block; color: #50cbe0; border: 1px solid #15566c; background: #0c3041; border-radius: 999px; padding: .25rem .55rem; margin-top: .45rem; font-size: .66rem; font-weight: 750; text-transform: uppercase; }
    .severity-number { color: #f07d85; font-size: 1.4rem; font-weight: 800; text-align: right; }
    .severity-grade { color: #f4c151; font-size: .75rem; font-weight: 750; text-transform: uppercase; }
    .section-title { color: #c9d4e1; font-size: .88rem; font-weight: 730; margin: .2rem 0 .8rem; }
    .status-line { color: #9aa9bc; font-size: .8rem; }
    .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: .5rem; background: var(--leaf); box-shadow: 0 0 12px rgba(24, 201, 144, .4); }
    @media (max-width: 700px) {
        .main .block-container { padding: 1.25rem .85rem 3rem; }
        .hero { margin-bottom: 1rem; }
        .hero-title { font-size: 2.15rem; }
        [data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 11px !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained models...")
def load_analyzer(classifier_path):
    return CitrusLeafAnalyzer(classifier_path)


def read_uploaded_image(payload):
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is larger than the 15 MB upload limit.")

    try:
        with Image.open(io.BytesIO(payload)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(payload)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("This file could not be decoded as a valid image.") from error

    width, height = image.size
    if min(width, height) < 32:
        raise ValueError("Image dimensions must be at least 32 by 32 pixels.")
    if max(width, height) > MAX_IMAGE_DIMENSION:
        raise ValueError("Image dimensions must not exceed 10,000 pixels per side.")
    return image


st.session_state.setdefault("upload_key", 0)
file_key = f"leaf-image-{st.session_state.upload_key}"
existing_upload = st.session_state.get(file_key)
existing_payload = existing_upload.getvalue() if existing_upload is not None else None
existing_image_key = (
    hashlib.sha256(existing_payload).hexdigest() if existing_payload else None
)
result = st.session_state.get("analysis")
show_result = (
    result is not None
    and existing_image_key is not None
    and st.session_state.get("analysis_key") == existing_image_key
    and result.get("severity_method") == "opencv"
)

if show_result:
    st.markdown(
        '<div class="page-kicker">CITRUS LEAF INTELLIGENCE</div>'
        '<div class="page-heading">Leaf analysis</div>'
        '<div class="status-line"><span class="status-dot"></span>'
        'Classification and severity assessment complete</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")
    image = read_uploaded_image(existing_payload)
    image_column, report_column = st.columns([0.72, 1.45], gap="large")

    with image_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">LEAF IMAGE</div>', unsafe_allow_html=True)
            st.image(image, width="stretch")
            st.caption(f"{image.width} × {image.height} pixels")
        if st.button("↻  Analyze another leaf", width="stretch"):
            st.session_state.pop("analysis", None)
            st.session_state.pop("analysis_key", None)
            st.session_state.upload_key += 1
            st.rerun()

    with report_column:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">AI PREDICTION · CONVNEXT</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="result-class">{result["predicted_class"].replace("_", " ")}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<span class="class-tag">Citrus leaf disease class</span>', unsafe_allow_html=True)
            st.progress(result["classification_confidence"])
            confidence_column, _ = st.columns([1, 1])
            with confidence_column:
                st.metric("Model confidence", f"{result['classification_confidence'] * 100:.2f}%")
            report = result["severity_report"]
            leaf_column, affected_column = st.columns(2)
            with leaf_column:
                st.metric("Total leaf pixels", f"{report['total_leaf_area']:,}")
            with affected_column:
                st.metric("Suspected affected pixels", f"{report['estimated_diseased_area']:,}")

        with st.container(border=True):
            header_column, percent_column = st.columns([1.4, 1])
            with header_column:
                st.markdown('<div class="panel-kicker">SEVERITY ASSESSMENT</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="severity-grade">{result["severity_category"]}</div>', unsafe_allow_html=True)
            with percent_column:
                severity_text = (
                    "Unavailable"
                    if result["severity_percentage"] is None
                    else f"{result['severity_percentage']:.2f}%"
                )
                st.markdown(f'<div class="severity-number">{severity_text}</div>', unsafe_allow_html=True)
            if result["severity_percentage"] is not None:
                st.progress(min(max(result["severity_percentage"] / 100, 0.0), 1.0))
            st.caption("Suspected area is a preliminary color/texture estimate. Verify highlighted tissue manually.")

        with st.expander("Reliability notes"):
            for warning in result["warnings"]:
                st.caption(f"• {warning}")

    st.markdown('<div class="section-title">Visual inspection</div>', unsafe_allow_html=True)
    report = result["severity_report"]
    leaf_mask_column, disease_mask_column, overlay_column = st.columns(3, gap="medium")
    with leaf_mask_column:
        with st.container(border=True):
            st.image(report["leaf_mask"], caption="Leaf segmentation", width="stretch")
    with disease_mask_column:
        with st.container(border=True):
            st.image(report["disease_mask"], caption="Suspected disease regions", width="stretch")
    with overlay_column:
        with st.container(border=True):
            st.image(report["overlay_image"], caption="Overlay on original", width="stretch")

    with st.expander("Other classifier scores"):
        score_columns = st.columns(min(3, len(result["top_predictions"])))
        for index, prediction in enumerate(result["top_predictions"]):
            with score_columns[index % len(score_columns)]:
                st.metric(
                    prediction["class"].replace("_", " "),
                    f"{prediction['confidence'] * 100:.2f}%",
                )
else:
    st.markdown(
        '<div class="hero">'
        '<div class="hero-badge">◈ &nbsp; FINAL YEAR RESEARCH PROJECT</div>'
        '<div class="hero-title">Intelligent Citrus Leaf '
        '<span class="accent-leaf">Disease</span><br>'
        '<span class="accent-leaf">Classification</span> &amp; '
        '<span class="accent-citrus">Severity Assessment</span></div>'
        '<div class="hero-copy">Upload a citrus leaf photo to receive a disease class, '
        'model confidence, and a preliminary pixel-level severity estimate.</div>'
        '<div class="tech-chips">'
        '<span class="tech-chip">ConvNeXt-Tiny</span>'
        '<span class="tech-chip">Severity assessment</span>'
        '<span class="tech-chip">Six disease classes</span>'
        '<span class="tech-chip">Pixel-area estimate</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    spacer_left, upload_column, spacer_right = st.columns([1, 2.35, 1])
    with upload_column:
        with st.container(border=True):
            st.markdown('<div class="upload-title">Upload a Citrus Leaf Image</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Leaf image",
                type=["jpg", "jpeg", "png"],
                key=file_key,
                label_visibility="collapsed",
            )
            image = None
            image_key = None
            if uploaded_file is not None:
                payload = uploaded_file.getvalue()
                image_key = hashlib.sha256(payload).hexdigest()
                try:
                    image = read_uploaded_image(payload)
                except ValueError as error:
                    st.error(str(error))
            if image is not None:
                image_column, info_column = st.columns([0.8, 1.2], vertical_alignment="center")
                with image_column:
                    st.image(image, width="stretch")
                with info_column:
                    st.markdown('<div class="section-title">Image ready for analysis</div>', unsafe_allow_html=True)
                    st.caption(f"{image.width} × {image.height} pixels")
                    st.caption(uploaded_file.name)
            st.markdown('<div class="upload-note">JPG · PNG · up to 15 MB</div>', unsafe_allow_html=True)
            analyze_clicked = st.button(
                "Analyze Leaf",
                type="primary",
                width="stretch",
                disabled=image is None,
            )

    if analyze_clicked and image is not None and image_key is not None:
        try:
            with st.spinner("Analyzing image..."):
                analyzer = load_analyzer(str(CLASSIFIER_CHECKPOINT))
                st.session_state.analysis = analyzer.analyze_citrus_leaf(image)
                st.session_state.analysis_key = image_key
            st.rerun()
        except Exception as error:
            st.session_state.pop("analysis", None)
            st.session_state.pop("analysis_key", None)
            st.error(f"Analysis could not be completed: {error}")