import os
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ----------------------------
# PATH HANDLING (CRITICAL FIX)
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "imdb_movies_clean.csv")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "data", "imdb_embeddings.npy")

# ----------------------------
# LOAD MODEL ONCE
# ----------------------------
print("Loading sentence transformer model once...")
MODEL = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2",
    device="cpu"
)

# ----------------------------
# LOAD DATA
# ----------------------------
print("Loading IMDb data for recommender...")
movies_df = pd.read_csv(DATA_PATH)
embeddings = np.load(EMBEDDINGS_PATH)

assert len(movies_df) == len(embeddings), "Data & embeddings size mismatch"
print("Recommender data loaded successfully")

# ----------------------------
# TIME CONTEXT
# ----------------------------
def time_context():
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "morning calm light movies"
    elif 12 <= hour < 18:
        return "afternoon entertainment movies"
    elif 18 <= hour < 23:
        return "evening family or relaxing movies"
    else:
        return "late night emotional or thoughtful movies"

# ----------------------------
# MOOD LOGIC
# ----------------------------
MOOD_GENRE_MAP = {
    "happy": {"Comedy": 0.30, "Animation": 0.25, "Family": 0.20},
    "sad": {"Drama": 0.35, "Romance": 0.25},
    "relaxed": {"Drama": 0.20, "Family": 0.20},
    "angry": {"Action": 0.35, "Thriller": 0.25},
    "fear": {"Horror": 0.40, "Thriller": 0.30},
    "neutral": {}
}

MOOD_WEIGHT = {
    "happy": 1.2,
    "sad": 1.5,
    "angry": 1.7,
    "fear": 1.6,
    "relaxed": 1.1,
    "neutral": 1.0
}

# ----------------------------
# HELPERS
# ----------------------------
def mood_genre_boost(genres, mood):
    if not genres or mood not in MOOD_GENRE_MAP:
        return 0.0
    boost = 0.0
    for g in genres.split(","):
        boost += MOOD_GENRE_MAP[mood].get(g.strip(), 0.0)
    return boost


def filter_by_region(df, region):
    if not region or "regions" not in df.columns:
        return df
    return df[df["regions"].str.contains(region.upper(), na=False)]


def filter_by_age(df, max_age):
    return df[df["age_rating"] <= max_age]


def diversify_results(df, top_k):
    diversified = []
    genre_count = {}

    for _, row in df.iterrows():
        genre = row["genres"].split(",")[0] if row["genres"] else ""
        genre_count[genre] = genre_count.get(genre, 0)

        if genre_count[genre] < 2:
            diversified.append(row)
            genre_count[genre] += 1

        if len(diversified) == top_k:
            break

    return pd.DataFrame(diversified)


def build_explanation(row, mood):
    reasons = []

    if row.get("mood_boost", 0) > 0:
        reasons.append(f"Matches your {mood} mood")

    if row.get("genres"):
        reasons.append(f"Genre: {row['genres'].split(',')[0]}")

    if row.get("popularity", 1) < 0.3 and row.get("similarity", 0) > 0.65:
        reasons.append("Underrated but highly relevant")

    return ", ".join(reasons)

# ----------------------------
# MAIN RECOMMENDER
# ----------------------------
def recommend_movies(
    user_text,
    mood="neutral",
    region="india",
    max_age=18,
    top_k=5
):

    mood_context = {
        "happy": "uplifting joyful positive movies",
        "sad": "emotional deep meaningful movies",
        "neutral": "balanced engaging movies",
        "angry": "intense action or cathartic movies",
        "fear": "thrilling suspense movies",
    }.get(mood, "balanced engaging movies")

    context = (
        f"{user_text}. "
        f"The user is feeling {mood}. "
        f"Preference for {mood_context}. "
        f"{time_context()}."
    )

    query_embedding = MODEL.encode([context])
    similarity_scores = cosine_similarity(query_embedding, embeddings)[0]

    movies_df["similarity"] = similarity_scores

    filtered = filter_by_age(movies_df.copy(), max_age)
    filtered = filter_by_region(filtered, region)

    if len(filtered) < top_k * 3:
        filtered = movies_df.copy()

    filtered["mood_boost"] = filtered["genres"].apply(
        lambda g: mood_genre_boost(g, mood)
    )

    popularity_boost = (
        (1 - filtered["popularity"]) *
        filtered["similarity"] *
        0.2
    )

    mood_weight = MOOD_WEIGHT.get(mood, 1.0)

    filtered["final_score"] = (
        (filtered["similarity"] * mood_weight)
        + popularity_boost
        + (filtered["mood_boost"] * 2.0)
    )

    max_score = filtered["final_score"].max()
    filtered["confidence"] = (filtered["final_score"] / max_score) * 100

    ranked = filtered.sort_values(by="final_score", ascending=False)
    results = diversify_results(ranked, top_k).reset_index(drop=True)

    results["why_this_movie"] = results.apply(
        lambda row: build_explanation(row, mood),
        axis=1
    )

    return results[
        [
            "primaryTitle",
            "titleType",
            "genres",
            "averageRating",
            "popularity",
            "age_rating",
            "episode_count",
            "final_score",
            "why_this_movie",
            "confidence"
        ]
    ]
