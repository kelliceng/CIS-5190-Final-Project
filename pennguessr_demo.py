"""Local, presentation-friendly frontend for the team's existing Img2GPS model.

Run from the repository root: python -m streamlit run pennguessr_demo.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from demo_inference import (
    checkpoints,
    exif_gps,
    haversine_m,
    load_project_model,
    predict_location,
    prepare_uploaded_image,
)

PROJECT_DIR = Path(__file__).resolve().parent


@st.cache_resource(show_spinner=False)
def cached_model(directory: str, checkpoint: str):
    # Load weights just once per checkpoint rather than once per interaction.
    return load_project_model(Path(directory), Path(checkpoint))


st.set_page_config(page_title="PennGuessr · Live Demo", page_icon="📍", layout="wide")
st.title("PennGuessr")
st.caption("Image → GPS  |  CIS 4190/5190 Applied Machine Learning")

with st.sidebar:
    st.header("Model")
    available = checkpoints(PROJECT_DIR)
    if not available:
        st.error("No .pth or .pt checkpoint found beside this app.")
        st.info("Copy your FINAL leaderboard checkpoint into the repository folder.")
        st.stop()
    choice = st.selectbox(
        "Checkpoint to demonstrate",
        available,
        format_func=lambda path: path.name,
        help="Pick the final checkpoint that belongs to the current model.py.",
    )
    if len(available) > 1:
        st.warning("Check that this is your final adaptive-blend checkpoint, not an older baseline.")
    st.caption("Uses your repository's model.py, preprocess.py, and eval_project_a.py.")
    st.caption("Prediction runs locally. Map tiles need an internet connection.")

uploaded = st.file_uploader("Upload a photograph", type=["jpg", "jpeg", "png", "webp"])
bytes_data = uploaded.getvalue() if uploaded else None
fingerprint = hashlib.sha256(bytes_data).hexdigest() if bytes_data else None
result_key = (fingerprint, str(choice.resolve())) if fingerprint else None

left, right = st.columns([1, 1.4], gap="large")
with left:
    if uploaded:
        st.image(bytes_data, caption=uploaded.name, use_container_width=True)
    else:
        st.info("Choose a photograph taken in the project area to start.")
    run = st.button(
        "Predict location", type="primary", use_container_width=True,
        disabled=uploaded is None,
    )

if run and uploaded is not None:
    try:
        with st.spinner("Loading model and locating photograph…"):
            model = cached_model(str(PROJECT_DIR), str(choice.resolve()))
            batch = prepare_uploaded_image(PROJECT_DIR, bytes_data, uploaded.name)
            lat, lon, elapsed = predict_location(model, batch)
            truth = exif_gps(bytes_data)
        st.session_state["demo_prediction"] = {
            "key": result_key, "lat": lat, "lon": lon,
            "elapsed_ms": elapsed, "truth": truth,
        }
    except Exception as exc:
        st.session_state.pop("demo_prediction", None)
        st.error(f"Couldn't produce a prediction: {exc}")
        st.exception(exc)

with right:
    result = st.session_state.get("demo_prediction")
    if not result or result["key"] != result_key:
        st.subheader("Predicted location")
        st.info("Your prediction and map will appear here.")
    else:
        pred = (result["lat"], result["lon"])
        st.subheader("Predicted location")
        a, b = st.columns(2)
        a.metric("Latitude", f"{pred[0]:.6f}°")
        b.metric("Longitude", f"{pred[1]:.6f}°")
        st.caption(f"Model inference: {result['elapsed_ms']:.0f} ms (excluding first-time loading/preprocessing)")

        truth = result["truth"]
        show_truth = False
        if truth:
            show_truth = st.checkbox("Reveal photograph's EXIF location", value=False)
        else:
            st.caption("This photograph has no readable GPS EXIF metadata; prediction still works.")

        markers = [{"lat": pred[0], "lon": pred[1], "color": "#E6575980", "size": 9}]
        if truth and show_truth:
            markers.append({"lat": truth[0], "lon": truth[1], "color": "#2A78CB80", "size": 9})
        st.map(
            pd.DataFrame(markers), latitude="lat", longitude="lon",
            color="color", size="size", zoom=18, height=480,
        )
        st.markdown("**Red:** predicted location")
        if truth and show_truth:
            st.markdown(f"**Blue:** photo GPS · **Error:** {haversine_m(pred, truth):.1f} meters")
            st.caption("Photo GPS is shown only for comparison, never supplied to the model.")
        st.link_button(
            "Open predicted point in Google Maps",
            f"https://www.google.com/maps?q={pred[0]:.7f},{pred[1]:.7f}",
        )

st.divider()
st.caption("Local demo only · Does not upload photos, modify model weights, or train on demo images.")
