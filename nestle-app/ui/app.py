import base64
import io
import os

import pandas as pd
import requests
import streamlit as st
from PIL import Image

# ── Config ─────────────────────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://localhost:8000")

CLASS_NAMES = [
    "magi_noodles", "mr_noodles", "chopstick_noodles", "nido_milk_packet",
    "dano_milk_packet", "diploma_milk_packet", "marks_milk_packet",
    "nescafe_coffee_single", "ama_coffee_single", "diploma_milk_box",
    "nido_milk_box", "dano_milk_box", "marks_milk_box",
]

st.set_page_config(
    page_title="Nestle Product Detector",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0f1117; }

/* Header */
.hero-header {
    background: linear-gradient(135deg, #1a1f3a 0%, #0d1b2a 50%, #1a2744 100%);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.hero-header h1 { color: #e2e8f0; font-size: 2.2rem; font-weight: 700; margin: 0; }
.hero-header p { color: #94a3b8; font-size: 1rem; margin: 0.4rem 0 0; }

/* Cards */
.metric-card {
    background: linear-gradient(135deg, #1e2433, #161b2e);
    border: 1px solid rgba(99,179,237,0.15);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin: 0.4rem 0;
    text-align: center;
}
.metric-card .value { font-size: 2rem; font-weight: 700; color: #63b3ed; }
.metric-card .label { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }

/* Pill badge */
.badge {
    display: inline-block;
    background: rgba(99,179,237,0.15);
    border: 1px solid rgba(99,179,237,0.3);
    color: #63b3ed;
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 2px;
}

/* Status dot */
.status-ok  { color: #68d391; font-weight: 600; }
.status-err { color: #fc8181; font-weight: 600; }

/* Section title */
.section-title {
    font-size: 1rem;
    font-weight: 600;
    color: #a0aec0;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 1.2rem 0 0.6rem;
    border-left: 3px solid #63b3ed;
    padding-left: 0.6rem;
}

/* Legend row */
.legend { display: flex; gap: 1.5rem; margin: 0.5rem 0; align-items: center; }
.legend-item { display: flex; align-items: center; gap: 0.4rem; font-size: 0.85rem; color: #a0aec0; }
.legend-box { width: 18px; height: 18px; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>🏭 Nestle Product Detector</h1>
    <p>YOLO26m · 13 Product Classes · Real-time Detection</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    conf = st.slider(
        "Confidence Threshold",
        min_value=0.10, max_value=0.90, value=0.25, step=0.05,
        help="Minimum confidence score to show a detection",
    )

    st.markdown("---")
    st.markdown("### 📡 API Status")
    try:
        r = requests.get(f"{API_URL}/health", timeout=4)
        if r.status_code == 200:
            data = r.json()
            st.markdown('<span class="status-ok">● Connected</span>', unsafe_allow_html=True)
            st.caption(f"Model loaded: {'✅' if data['model_loaded'] else '❌'}")
            st.caption(f"Classes: {data['num_classes']}")
        else:
            st.markdown('<span class="status-err">● API error</span>', unsafe_allow_html=True)
    except Exception:
        st.markdown('<span class="status-err">● Offline</span>', unsafe_allow_html=True)
        st.caption("Make sure the API container is running")

    st.markdown("---")
    st.markdown("### 🏷️ Classes")
    for cname in CLASS_NAMES:
        st.markdown(f'<span class="badge">{cname}</span>', unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_single, tab_batch = st.tabs(["🔍  Single Image", "📦  Batch Upload"])


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE IMAGE TAB
# ══════════════════════════════════════════════════════════════════════════════
with tab_single:
    col_upload, col_result = st.columns([1, 1.6], gap="large")

    with col_upload:
        st.markdown('<div class="section-title">Upload Image</div>', unsafe_allow_html=True)
        img_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            key="single_img",
        )

        st.markdown('<div class="section-title">Ground Truth Label (optional)</div>', unsafe_allow_html=True)
        lbl_file = st.file_uploader(
            "Upload YOLO .txt label file",
            type=["txt"],
            key="single_lbl",
            help="If provided, green GT boxes will be drawn on the image",
        )

        if img_file:
            st.image(img_file, caption="Original image", use_container_width=True)
            img_file.seek(0)

        run_btn = st.button("🚀  Run Detection", type="primary",
                            disabled=img_file is None, use_container_width=True)

    with col_result:
        if run_btn and img_file:
            with st.spinner("Running inference…"):
                files = {"image": (img_file.name, img_file.read(), img_file.type)}
                if lbl_file:
                    lbl_file.seek(0)
                    files["label"] = (lbl_file.name, lbl_file.read(), "text/plain")

                try:
                    resp = requests.post(
                        f"{API_URL}/predict/single",
                        files=files,
                        data={"conf": conf},
                        timeout=60,
                    )
                    resp.raise_for_status()
                    result = resp.json()

                    # ── Annotated image ──────────────────────────────────
                    st.markdown('<div class="section-title">Annotated Result</div>',
                                unsafe_allow_html=True)

                    has_gt = bool(result.get("ground_truth"))
                    st.markdown(f"""
                    <div class="legend">
                        <div class="legend-item">
                            <div class="legend-box" style="background:#00dc00;"></div>
                            Ground Truth {"(provided)" if has_gt else "(not uploaded)"}
                        </div>
                        <div class="legend-item">
                            <div class="legend-box" style="background:#dc0000;"></div>
                            Prediction
                        </div>
                    </div>""", unsafe_allow_html=True)

                    img_bytes = base64.b64decode(result["annotated_image_base64"])
                    st.image(Image.open(io.BytesIO(img_bytes)), use_container_width=True)

                    # ── Metrics ──────────────────────────────────────────
                    st.markdown('<div class="section-title">Detection Summary</div>',
                                unsafe_allow_html=True)

                    m1, m2, m3 = st.columns(3)
                    m1.markdown(f"""<div class="metric-card">
                        <div class="value">{result['total_objects']}</div>
                        <div class="label">Total Objects</div></div>""",
                        unsafe_allow_html=True)
                    m2.markdown(f"""<div class="metric-card">
                        <div class="value">{len(result['class_counts'])}</div>
                        <div class="label">Unique Classes</div></div>""",
                        unsafe_allow_html=True)
                    m3.markdown(f"""<div class="metric-card">
                        <div class="value">{len(result['ground_truth'])}</div>
                        <div class="label">GT Objects</div></div>""",
                        unsafe_allow_html=True)

                    # ── Per-class count table ─────────────────────────────
                    st.markdown('<div class="section-title">Product Count by Class</div>',
                                unsafe_allow_html=True)
                    counts = result["class_counts"]
                    if counts:
                        df = pd.DataFrame(
                            [{"Class": k, "Count": v} for k, v in sorted(
                                counts.items(), key=lambda x: -x[1])]
                        )
                        st.dataframe(df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No objects detected above threshold.")

                    # ── Prediction detail table ───────────────────────────
                    with st.expander("📋 Full Prediction Details"):
                        preds = result["predictions"]
                        if preds:
                            df_pred = pd.DataFrame([{
                                "Class": p["class_name"],
                                "Confidence": f"{p['confidence']:.3f}",
                                "x1": int(p["bbox"][0]),
                                "y1": int(p["bbox"][1]),
                                "x2": int(p["bbox"][2]),
                                "y2": int(p["bbox"][3]),
                            } for p in sorted(preds, key=lambda x: -x["confidence"])])
                            st.dataframe(df_pred, use_container_width=True, hide_index=True)
                        else:
                            st.write("No predictions.")

                except requests.exceptions.RequestException as e:
                    st.error(f"API error: {e}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")
        elif not run_btn:
            st.markdown("""
            <div style="display:flex;align-items:center;justify-content:center;
                        height:300px;border:2px dashed rgba(99,179,237,0.2);
                        border-radius:12px;color:#4a5568;flex-direction:column;gap:0.5rem;">
                <span style="font-size:2.5rem;">📷</span>
                <span>Upload an image and click Run Detection</span>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# BATCH TAB
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown('<div class="section-title">Upload Multiple Images</div>',
                unsafe_allow_html=True)

    batch_files = st.file_uploader(
        "Choose images (jpg / png)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_imgs",
    )

    if batch_files:
        st.caption(f"✅ {len(batch_files)} image(s) selected")

    run_batch_btn = st.button(
        "🚀  Run Batch Detection",
        type="primary",
        disabled=not batch_files,
        use_container_width=False,
    )

    if run_batch_btn and batch_files:
        with st.spinner(f"Processing {len(batch_files)} images…"):
            files_payload = [
                ("images", (f.name, f.read(), f.type)) for f in batch_files
            ]
            try:
                resp = requests.post(
                    f"{API_URL}/predict/batch",
                    files=files_payload,
                    data={"conf": conf},
                    timeout=300,
                )
                resp.raise_for_status()
                result = resp.json()

                # ── Summary metrics ──────────────────────────────────────
                st.markdown('<div class="section-title">Batch Summary</div>',
                            unsafe_allow_html=True)

                total_imgs = len(result["results"])
                total_objs = sum(r["total_objects"] for r in result["results"])
                summary = result["summary"]

                c1, c2, c3 = st.columns(3)
                c1.markdown(f"""<div class="metric-card">
                    <div class="value">{total_imgs}</div>
                    <div class="label">Images Processed</div></div>""",
                    unsafe_allow_html=True)
                c2.markdown(f"""<div class="metric-card">
                    <div class="value">{total_objs}</div>
                    <div class="label">Total Objects</div></div>""",
                    unsafe_allow_html=True)
                c3.markdown(f"""<div class="metric-card">
                    <div class="value">{len(summary)}</div>
                    <div class="label">Classes Found</div></div>""",
                    unsafe_allow_html=True)

                # ── Summary table ────────────────────────────────────────
                st.markdown('<div class="section-title">Class Totals Across All Images</div>',
                            unsafe_allow_html=True)
                if summary:
                    df_sum = pd.DataFrame([
                        {"Class": k, "Total Count": v}
                        for k, v in sorted(summary.items(), key=lambda x: -x[1])
                    ])
                    st.dataframe(df_sum, use_container_width=True, hide_index=True)
                    st.bar_chart(
                        pd.Series(
                            {k: v for k, v in sorted(summary.items(), key=lambda x: -x[1])},
                            name="Count",
                        )
                    )
                else:
                    st.info("No objects detected in any image.")

                # ── Per-image breakdown ───────────────────────────────────
                st.markdown('<div class="section-title">Per-Image Breakdown</div>',
                            unsafe_allow_html=True)

                all_classes_found = sorted(set(
                    c for r in result["results"] for c in r["class_counts"]
                ))
                rows = []
                for r in result["results"]:
                    row = {"filename": r["filename"], "total": r["total_objects"]}
                    for c in all_classes_found:
                        row[c] = r["class_counts"].get(c, 0)
                    rows.append(row)

                df_detail = pd.DataFrame(rows)
                st.dataframe(df_detail, use_container_width=True, hide_index=True)

                # ── CSV download ─────────────────────────────────────────
                st.markdown('<div class="section-title">Download Report</div>',
                            unsafe_allow_html=True)
                token = result["csv_download_token"]
                csv_resp = requests.get(f"{API_URL}/report/{token}", timeout=10)
                if csv_resp.status_code == 200:
                    st.download_button(
                        label="⬇️  Download CSV Report",
                        data=csv_resp.content,
                        file_name=f"batch_report_{token[:8]}.csv",
                        mime="text/csv",
                        type="primary",
                    )

            except requests.exceptions.RequestException as e:
                st.error(f"API error: {e}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
    elif not run_batch_btn:
        st.markdown("""
        <div style="display:flex;align-items:center;justify-content:center;
                    height:220px;border:2px dashed rgba(99,179,237,0.2);
                    border-radius:12px;color:#4a5568;flex-direction:column;gap:0.5rem;margin-top:1rem;">
            <span style="font-size:2.5rem;">📦</span>
            <span>Upload multiple images to generate a batch report</span>
        </div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;color:#4a5568;font-size:0.78rem;margin-top:3rem;
            padding-top:1rem;border-top:1px solid rgba(255,255,255,0.05);">
    Nestle Product Detector · YOLO26m · Powered by FastAPI + Streamlit
</div>""", unsafe_allow_html=True)
