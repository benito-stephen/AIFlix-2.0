import streamlit as st
import logging
import pandas as pd

from recommender import recommend_movies, MOOD_GENRE_MAP
from mood_detector import detect_mood_from_camera
from history_manager import HistoryManager
from image_fetcher import ImageFetcher
from config import OMDB_API_KEY

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="AIFlix 2.0",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# INIT MODULES
# ----------------------------
history_manager = HistoryManager()

# Force update if session has empty key but config has value
if "omdb_api_key" not in st.session_state or not st.session_state.omdb_api_key:
    st.session_state.omdb_api_key = OMDB_API_KEY

image_fetcher = ImageFetcher(api_key=st.session_state.omdb_api_key)

# ----------------------------
# LOGGING
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ----------------------------
# PREMIUM CSS THEME
# ----------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700&family=Inter:wght@400;600&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }

    /* Hero Title Gradient */
    .hero-title {
        background: linear-gradient(90deg, #FF4B2B 0%, #FF416C 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        font-weight: 800;
        margin-bottom: 0px;
    }

    /* Cards */
    .movie-card {
        background: linear-gradient(145deg, #1e1e24, #23232a);
        border-radius: 15px;
        padding: 0;
        overflow: hidden;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin-bottom: 25px;
        border: 1px solid #333;
    }
    
    .movie-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.5);
        border-color: #FF416C;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #FF4B2B 0%, #FF416C 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover {
        opacity: 0.9;
        border: none;
        color: white;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #121212;
    }
    
    /* Input Fields */
    .stTextInput > div > div > input {
        border-radius: 8px;
        background-color: #1a1a1a;
        color: white;
        border: 1px solid #333;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------
# SESSION STATE INIT
# ----------------------------
if "use_camera" not in st.session_state:
    st.session_state.use_camera = False

if "detected_mood" not in st.session_state:
    st.session_state.detected_mood = None

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "current_mood" not in st.session_state:
    st.session_state.current_mood = "neutral"

# ----------------------------
# SIDEBAR
# ----------------------------
st.sidebar.markdown("<h2 style='color: #FF416C;'>� AIFlix</h2>", unsafe_allow_html=True)

# API Key Input
with st.sidebar.expander("⚙️ Settings"):
    api_key_input = st.text_input("OMDB API Key", type="password", value=st.session_state.omdb_api_key)
    if api_key_input != st.session_state.omdb_api_key:
        st.session_state.omdb_api_key = api_key_input
        image_fetcher = ImageFetcher(api_key=api_key_input)
    st.caption("Required for movie posters. Get one at omdbapi.com (free).")

st.sidebar.markdown("---")

# Profile Selection
PROFILES = {
    "Guest": {"max_age": 18, "default_mood": "neutral"},
    "Kids": {"max_age": 12, "default_mood": "happy"},
    "Teen": {"max_age": 16, "default_mood": "neutral"},
    "Adult": {"max_age": 18, "default_mood": "neutral"}
}
profile_name = st.sidebar.selectbox("👤 Who's watching?", list(PROFILES.keys()))
profile = PROFILES[profile_name]

# Content Type (New Feature)
st.sidebar.markdown("### 📺 Content")
content_type_labels = st.sidebar.multiselect(
    "Type",
    ["Movies", "TV Series"],
    default=["Movies"]
)
# Map labels to DB values
content_map = {"Movies": "movie", "TV Series": "tvSeries"}
selected_content_types = [content_map[c] for c in content_type_labels]

if not selected_content_types:
    st.sidebar.warning("Select at least one type!")
    selected_content_types = ["movie"]

# Mood Configuration
st.sidebar.markdown("### 🎭 Detection")
st.session_state.use_camera = st.sidebar.checkbox("📷 Use Camera", value=st.session_state.use_camera)
use_camera = st.session_state.use_camera

region = st.sidebar.selectbox("🌍 Region", ["india", "us", "uk", "global"])
top_k = st.sidebar.slider("🎯 Recommendations", 3, 12, 6)

# History Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 📜 History")
if st.sidebar.button("Clear History"):
    history_manager.clear_history()
    st.sidebar.success("Cleared!")

history = history_manager.load_history()
if history:
    for item in history[:5]:
        st.sidebar.caption(f"👁️ {item['title']} ({item['rating']})")
else:
    st.sidebar.caption("No recent history")


# ----------------------------
# MAIN CONTENT
# ----------------------------
st.markdown('<p class="hero-title">Discover Your Next Obsession</p>', unsafe_allow_html=True)
st.markdown("### AI-Powered Emotional Recommendations")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### 💭 Describe your mood or plot idea", unsafe_allow_html=True)
    user_text = st.text_input(
        "Input",
        placeholder="e.g. 'I want a mind-bending sci-fi' or 'Something inspiring like Rocky'",
        label_visibility="collapsed"
    )

with col2:
    all_moods = list(MOOD_GENRE_MAP.keys())
    manual_mood = st.selectbox("Mood", all_moods, index=all_moods.index("neutral"))

# Camera Logic
mood = manual_mood
mood_source = "Manual"

if use_camera:
    st.markdown("### 📸 Face Analysis")
    camera_image = st.camera_input("Capture extraction", label_visibility="collapsed")
    
    if camera_image:
        with st.spinner("Analyzing micro-expressions..."):
            detected = detect_mood_from_camera(camera_image)
            if detected:
                mood = detected
                mood_source = "Camera AI"
                st.success(f"Detected: **{mood.capitalize()}**")
            else:
                st.warning("Could not detect face. Using manual mood.")

# Recommendation Logic
st.markdown("---")
if st.button("✨ Find Matches", type="primary", use_container_width=True):
    if not user_text.strip():
        st.error("Please tell us what you're looking for!")
    else:
        # Prepare history for personalization
        watched_titles = [item['title'] for item in history_manager.load_history()]
        
        with st.spinner(f"Curating a {mood} playlist for you..."):
            results = recommend_movies(
                user_text=user_text,
                mood=mood,
                region=region,
                max_age=profile["max_age"],
                top_k=top_k,
                content_types=selected_content_types,
                watched_titles=watched_titles
            )
            st.session_state.search_results = results
            st.session_state.current_mood = mood

# Default: Trending (if no search results yet)
if st.session_state.search_results is None:
    from recommender import get_trending_movies
    # Fetch trending once or per session
    if "trending_cache" not in st.session_state:
         st.session_state.trending_cache = get_trending_movies(top_k=6, content_types=selected_content_types)
    
    st.markdown("### 🔥 Trending & Underrated Gems")
    st.caption("A mix of what everyone's watching and hidden treasures.")
    
    results = st.session_state.trending_cache
    
    # We use the same loop structure, just different variable
    # Reuse display logic? We can just set results locally here
    # But wait, we have the block below 'if st.session_state.search_results is not None'.
    # We should merge logic.
    pass
else:
    results = st.session_state.search_results
    st.markdown(f"### 🍿 Top Picks for **{st.session_state.current_mood.capitalize()}**")


# Common Display Loop
# If results are available (either Search or Trending)
if 'results' in locals() and results is not None:
    cols = st.columns(3)
    
    for idx, (_, row) in enumerate(results.iterrows()):
        with cols[idx % 3]:
            poster_url = image_fetcher.fetch_poster(row['primaryTitle'])
            
            why_text = row.get('why_this_movie', '')
            
            with st.container():
                st.markdown(f"""
                <div class="movie-card">
                    <img src="{poster_url}" style="width:100%; height:300px; object-fit:cover;">
                    <div style="padding:15px;">
                        <h4 style="color:white; margin:0;">{row['primaryTitle']}</h4>
                        <p style="color:#aaa; font-size:0.8rem; margin-top:5px;">
                            ⭐ {row['averageRating']} | {row['genres'].split(',')[0]}
                        </p>
                        <p style="color:#ddd; font-size:0.9rem; font-style:italic;">
                            "{why_text}"
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Add to History Button
                key = f"hist_{row['primaryTitle']}_{idx}"
                if st.button("➕ Add to History", key=key, use_container_width=True):
                    added = history_manager.add_to_history({
                        "title": row['primaryTitle'],
                        "genres": row['genres'],
                        "rating": row['averageRating']
                    })
                    if added:
                        st.toast(f"Added {row['primaryTitle']} to history")
                        st.rerun()
                    else:
                        st.toast(f"{row['primaryTitle']} is already in history", icon="⚠️")
                
                st.markdown("<br>", unsafe_allow_html=True)


