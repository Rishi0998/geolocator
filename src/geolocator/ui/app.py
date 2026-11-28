"""Streamlit MVP Interface for Image Geolocation System."""

from __future__ import annotations

import asyncio

import folium
import streamlit as st
from streamlit_folium import st_folium

from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context, GranularityLevel, PipelineMode

st.set_page_config(
    page_title="Geolocator AI",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Image Geolocation System")
st.caption(
    "Production multi-signal image geolocation with conformal uncertainty calibration and strict privacy rules."
)

# Terms note & hard rules
st.info(
    "🔒 **Privacy & Ethics Notice**: This system is designed for lawful research, scene analysis, and open-source verification. "
    "It must **never** be used to locate private individuals without consent. Uploaded images are processed in memory and never stored."
)


@st.cache_resource
def get_pipeline():
    return GeolocationPipeline()


pipeline = get_pipeline()

col_left, col_right = st.columns([1, 1], gap="medium")

with col_left:
    st.subheader("1. Query Image & Settings")
    uploaded_file = st.file_uploader(
        "Upload Image (JPEG, PNG, WebP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    owner_confirmed = st.checkbox(
        "I own this photo or have explicit permission to inspect it",
        value=False,
        help="Required to unlock street-level resolution. If unchecked, output is restricted to city/region level.",
    )

    mode = st.selectbox("Pipeline Mode", options=["accurate", "fast"], index=0)

    locate_btn = st.button(
        "📍 Geopredict Location", type="primary", disabled=(uploaded_file is None)
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Query Photo", use_container_width=True)

with col_right:
    st.subheader("2. Geolocation Prediction & Evidence")

    if locate_btn and uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        ctx = Context(
            owner_confirmed=owner_confirmed,
            mode=PipelineMode(mode),
            offline_only=True,
        )

        with st.spinner("Analyzing EXIF, visual embeddings, and spatial priors..."):
            # Run async pipeline in sync Streamlit context
            prediction = asyncio.run(pipeline.locate(image_bytes, ctx))

        # Check for coarse granularity warning
        if prediction.granularity in [GranularityLevel.COUNTRY, GranularityLevel.REGION]:
            st.warning(
                f"⚠️ **Honest Uncertainty**: Confidence is broad ({prediction.granularity.value.upper()} level). Precision was not fabricated."
            )

        # Best Guess Metric Summary
        st.success(f"**Predicted Location**: {prediction.address or 'Unknown Address'}")
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Coordinates", f"{prediction.best.lat:.4f}, {prediction.best.lon:.4f}")
        m_col2.metric("Uncertainty Radius", f"±{prediction.confidence_radius_km:.1f} km")
        m_col3.metric("Granularity", prediction.granularity.value.upper())

        # Folium Interactive Map
        m = folium.Map(
            location=[prediction.best.lat, prediction.best.lon],
            zoom_start=11 if prediction.confidence_radius_km < 30 else 6,
            tiles="CartoDB dark_matter",
        )

        # Confidence uncertainty circle
        folium.Circle(
            location=[prediction.best.lat, prediction.best.lon],
            radius=prediction.confidence_radius_km * 1000.0,
            color="#3b82f6",
            fill=True,
            fill_color="#3b82f6",
            fill_opacity=0.2,
            tooltip=f"90% Conformal Region (±{prediction.confidence_radius_km:.1f} km)",
        ).add_to(m)

        # Best guess pinpoint
        folium.Marker(
            location=[prediction.best.lat, prediction.best.lon],
            popup=f"Best Guess: {prediction.address}",
            icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
        ).add_to(m)

        # Top candidate markers
        for i, cand in enumerate(prediction.candidates):
            folium.CircleMarker(
                location=[cand.lat, cand.lon],
                radius=6,
                color="#10b981",
                fill=True,
                fill_color="#10b981",
                fill_opacity=0.7,
                popup=f"Candidate #{i + 1}: {cand.prob * 100:.1f}% ({cand.source})",
            ).add_to(m)

        st_folium(m, height=420, use_container_width=True)

        # Evidence Dossier Accordions
        st.subheader("3. Multi-Signal Evidence Report")
        for ev in prediction.evidences:
            with st.expander(f"Signal: {ev.name.upper()} (Weight: {ev.weight:.1f})"):
                st.write(ev.description)
                if ev.raw_output:
                    st.json(ev.raw_output)

        # Raw JSON Download
        pred_json = prediction.model_dump_json(indent=2)
        st.download_button(
            label="💾 Download Prediction JSON",
            data=pred_json,
            file_name="geolocation_prediction.json",
            mime="application/json",
        )
