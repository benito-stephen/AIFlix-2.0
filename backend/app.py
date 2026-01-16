import streamlit as st
import logging

from recommender import recommend_movies
from mood_detector import detect_mood_from_camera

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="AIFlix – Mood Based Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ----------------------------
# LOGGING
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ----------------------------
# PROFILE DEFINITIONS
# ----------------------------
PROFILES = {
    "Guest": {"max_age": 18, "default_mood": "neutral"},
    "Kids": {"max_age": 12, "default_mood": "happy"},
    "Teen": {"max_age": 16, "default_mood": "neutral"},
    "Adult": {"max_age": 18, "default_mood": "neutral"}
}

# ----------------------------
# SESSION STATE INIT
# ----------------------------
if "use_camera" not in st.session_state:
    st.session_state.use_camera = False

if "detected_mood" not in st.session_state:
    st.session_state.detected_mood = None

# ----------------------------
# SIDEBAR UI
# ----------------------------
st.sidebar.title("🎥 AIFlix")

profile_name = st.sidebar.selectbox(
    "Who's watching?",
    list(PROFILES.keys())
)

profile = PROFILES[profile_name]

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎭 Mood Detection")

# 🔥 SESSION-BASED CAMERA TOGGLE
st.session_state.use_camera = st.sidebar.checkbox(
    "📷 Use Camera for Mood Detection",
    value=st.session_state.use_camera
)

use_camera = st.session_state.use_camera

region = st.sidebar.selectbox(
    "🌍 Region",
    ["india", "us", "uk", "global"]
)

top_k = st.sidebar.slider(
    "🎯 Number of recommendations",
    min_value=3,
    max_value=10,
    value=5
)

# ----------------------------
# MAIN UI
# ----------------------------
st.title("🎬 Find Movies That Match Your Mood")
st.markdown(
    "An **AI-powered, emotion-aware movie recommendation system** "
    "using NLP, computer vision, and IMDb data."
)

user_text = st.text_input(
    "What do you feel like watching?",
    placeholder="e.g. relaxing family movie"
)

manual_mood = st.selectbox(
    "Select mood (used if camera is off or fails)",
    ["neutral", "happy", "sad", "angry", "fear"]
)

# ----------------------------
# CAMERA INPUT (THIS ENABLES CAMERA)
# ----------------------------
camera_image = None

if use_camera:
    st.markdown("### 📷 Camera Input")
    camera_image = st.camera_input(
        "Capture your face",
        key="camera_input"
    )

# ----------------------------
# MOOD RESOLUTION
# ----------------------------
mood = manual_mood
mood_source = "manual"

if use_camera and camera_image is not None:
    with st.spinner("Analyzing facial emotion..."):
        try:
            detected = detect_mood_from_camera(camera_image)
            if detected:
                mood = detected
                mood_source = "camera"
                st.session_state.detected_mood = detected
                st.success(f"🎭 Detected Mood: **{mood.capitalize()}**")
            else:
                st.warning("Face not detected clearly. Using selected mood.")
        except Exception as e:
            logging.warning(f"Camera detection error: {e}")
            st.error("Camera mood detection failed")

# ----------------------------
# RECOMMEND BUTTON
# ----------------------------
if st.button("🎯 Recommend Movies"):
    if not user_text.strip():
        st.error("Please enter what you want to watch")
    else:
        logging.info(
            f"Recommendation | profile={profile_name} | "
            f"text='{user_text}' | mood='{mood}' | "
            f"source={mood_source} | region='{region}' | "
            f"max_age={profile['max_age']}"
        )

        with st.spinner("Finding the best matches for you..."):
            results = recommend_movies(
                user_text=user_text,
                mood=mood,
                region=region,
                max_age=profile["max_age"],
                top_k=top_k
            )

        st.subheader("🍿 Recommended For You")
        st.caption(f"Mood used: **{mood.capitalize()}** ({mood_source})")

        cols = st.columns(top_k)
        for col, (_, row) in zip(cols, results.iterrows()):
            with col:
                st.markdown(f"### {row['primaryTitle']}")
                st.markdown(f"**Genre:** {row['genres']}")
                st.markdown(f"**IMDb Rating:** {row['averageRating']}")
                st.markdown(f"**Why:** {row['why_this_movie']}")
                st.progress(int(row["confidence"]))

# ----------------------------
# FOOTER
# ----------------------------
st.markdown("---")
st.caption("AIFlix | Emotion-Aware Movie Recommendation System")

