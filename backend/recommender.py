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
    "exciting": {"Action": 0.35, "Adventure": 0.30, "Sci-Fi": 0.25},
    "romantic": {"Romance": 0.40, "Drama": 0.20},
    "thought-provoking": {"Documentary": 0.40, "Biography": 0.30, "Drama": 0.20},
    "suspenseful": {"Thriller": 0.40, "Mystery": 0.30, "Crime": 0.25},
    "inspiring": {"Biography": 0.35, "Sport": 0.30, "Drama": 0.20},
    "neutral": {}
}

MOOD_WEIGHT = {
    "happy": 1.2,
    "sad": 1.5,
    "angry": 1.7,
    "fear": 1.6,
    "relaxed": 1.1,
    "exciting": 1.4,
    "romantic": 1.5,
    "thought-provoking": 1.3,
    "suspenseful": 1.6,
    "inspiring": 1.4,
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
    # More natural explanation generation
    reasons = []
    
    # Mood specific
    if row.get("mood_boost", 0) > 0:
        if mood == "happy":
            reasons.append("Perfect for a good laugh")
        elif mood == "sad":
            reasons.append("Cathartic and emotional")
        elif mood == "fear":
            reasons.append("Spine-chilling choice")
        elif mood == "exciting":
            reasons.append("Adrenaline pumping action")
        else:
            reasons.append(f"Matches your {mood} vibe")

    # Genre
    if row.get("genres"):
        genre = row['genres'].split(',')[0]
        reasons.append(f"It's a top-tier {genre}")

    # Underrated / Popularity
    pop = row.get("popularity", 1)
    if pop < 0.1 and row.get("averageRating", 0) > 8.0:
        reasons.append("A hidden masterpiece")
    elif pop > 0.5:
        reasons.append("A global favorite")

    return " • ".join(reasons)

# ----------------------------
# MAIN RECOMMENDER
# ----------------------------
def recommend_movies(
    user_text,
    mood="neutral",
    region="india",
    max_age=18,
    top_k=5,
    content_types=["movie"], # Default to movies only
    watched_titles=None      # List of strings
):

    mood_context = {
        "happy": "uplifting joyful positive movies",
        "sad": "emotional deep meaningful movies",
        "neutral": "balanced engaging movies",
        "angry": "intense action or cathartic movies",
        "fear": "thrilling suspense movies",
        "exciting": "fast-paced adrenaline adventure movies",
        "romantic": "love relationship touching movies",
        "thought-provoking": "intellectual documentary deep movies",
        "suspenseful": "mystery tension edge-of-seat movies",
        "inspiring": "motivational success spirit movies",
    }.get(mood, "balanced engaging movies")

    # ----------------------------
    # SEMANTIC CONTEXT REFINEMENT
    # ----------------------------
    # If user provides specific text, prioritize it over generic mood prompts
    if len(user_text.strip()) > 5:
        context = f"{user_text}. (Style: {mood_context})"
    else:
        context = (
            f"The user is feeling {mood}. "
            f"Preference for {mood_context}. "
            f"{user_text}"
        )

    query_embedding = MODEL.encode([context])
    similarity_scores = cosine_similarity(query_embedding, embeddings)[0]

    movies_df["similarity"] = similarity_scores

    # Filter by Content Type
    # ensure content_types is a list, if not make it one
    if isinstance(content_types, str):
        content_types = [content_types]
        
    filtered = movies_df[movies_df["titleType"].isin(content_types)].copy()
    
    filtered = filter_by_age(filtered, max_age)
    filtered = filter_by_region(filtered, region)

    if len(filtered) < top_k * 3:
        # Fallback if too strict, but try to keep type constraint if possible
        filtered = movies_df[movies_df["titleType"].isin(content_types)].copy()

    # Mood Boosting
    filtered["mood_boost"] = filtered["genres"].apply(
        lambda g: mood_genre_boost(g, mood)
    )

    # ----------------------------
    # TEXT SEMANTIC BOOST
    # ----------------------------
    # Explicitly boost genres mentioned in text
    def get_text_boost(genres, text):
        text = text.lower()
        score = 0.0
        # Map keywords to Genre
        keywords = {
            "funny": "Comedy", "comedy": "Comedy", "hilarious": "Comedy",
            "scary": "Horror", "horror": "Horror", "spooky": "Horror",
            "action": "Action", "fight": "Action",
            "love": "Romance", "romantic": "Romance",
            "sci-fi": "Sci-Fi", "science fiction": "Sci-Fi", "space": "Sci-Fi",
            "drama": "Drama", "sad": "Drama", "emotional": "Drama",
            "cartoon": "Animation", "animated": "Animation",
            "documentary": "Documentary", "doc": "Documentary",
            "thriller": "Thriller", "suspense": "Thriller",
            "family": "Family", "kids": "Family"
        }
        
        current_genres = genres.split(",") if genres else []
        for word, genre in keywords.items():
            if word in text and genre in current_genres:
                score += 0.3 # Significant boost for explicit mention
        return score

    filtered["text_boost"] = filtered["genres"].apply(
        lambda g: get_text_boost(g, user_text)
    )

    popularity_boost = (
        (1 - filtered["popularity"]) *
        filtered["similarity"] *
        0.2
    )

    mood_weight = MOOD_WEIGHT.get(mood, 1.0)
    
    # ----------------------------
    # HISTORY BOOST
    # ----------------------------
    history_score = 0.0
    if watched_titles:
        # Find indices of watched movies that exist in our DB
        watched_indices = movies_df[movies_df["primaryTitle"].isin(watched_titles)].index
        
        if len(watched_indices) > 0:
            # Get embeddings of watched movies
            watched_embeddings = embeddings[watched_indices]
            
            # Calculate similarity between ALL candidates and ALL watched movies
            # Result is (n_candidates, n_watched)
            # We take mean across watched movies to get "closeness to user taste"
            # Note: We compute this for the filtered subset for efficiency
            
            # Get embeddings for filtered subset
            # mapping filtered index -> global index
            filtered_global_indices = filtered.index
            candidate_embeddings = embeddings[filtered_global_indices]
            
            # (n_candidates, n_watched)
            hist_sim_matrix = cosine_similarity(candidate_embeddings, watched_embeddings)
            
            # Take max similarity (closest match to anything observed) 
            # or mean (average taste). Max is usually better for "similar to X"
            history_score = np.max(hist_sim_matrix, axis=1) * 0.3 # 0.3 weight
            
    filtered["final_score"] = (
        (filtered["similarity"] * mood_weight)
        + popularity_boost
        + (filtered["mood_boost"] * 2.0)
        + (filtered["text_boost"] * 2.5) # High weight for explicit user query
    )
    
    if isinstance(history_score, (np.ndarray, float, int)):
         filtered["final_score"] += history_score

    max_score = filtered["final_score"].max()
    filtered["confidence"] = (filtered["final_score"] / max_score) * 100

    # ----------------------------
    # EXCLUDE WATCHED
    # ----------------------------
    if watched_titles:
        # Filter out movies that are exactly in the watched list
        # We do this AFTER scoring so we can use their embeddings for boosting (already done),
        # but BEFORE returning final top_k
        filtered = filtered[~filtered["primaryTitle"].isin(watched_titles)]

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

# ----------------------------
# TRENDING / UNDERRATED
# ----------------------------
def get_trending_movies(top_k=5, content_types=["movie"]):
    """
    Returns a mix of:
    - 80% Top Popularity (Trending)
    - 20% Underrated (High Rating, Low Popularity)
    """
    # ensure content_types is a list
    if isinstance(content_types, str):
        content_types = [content_types]
        
    filtered = movies_df[movies_df["titleType"].isin(content_types)].copy()
    
    # 1. Trending: Top by popularity (descending)
    # Note: In this specific dataset processing, popularity 1.0 is max, 0 is min.
    # We want highest popularity.
    trending = filtered.sort_values(by="popularity", ascending=False).head(top_k * 2)
    
    # 2. Underrated: High rating (> 7.5) but low popularity (< 0.1)
    # Using 0.1 as threshold based on stats (mean is 0.01)
    underrated = filtered[
        (filtered["averageRating"] >= 7.5) & 
        (filtered["popularity"] < 0.1) & 
        (filtered["popularity"] > 0.005) # avoid obscure noise
    ].sample(frac=1.0).head(top_k) # Shuffle
    
    # Mix: 80% Trending, 20% Underrated
    n_underrated = max(1, int(top_k * 0.2))
    n_trending = top_k - n_underrated
    
    final_mix = pd.concat([
        trending.head(n_trending),
        underrated.head(n_underrated)
    ])
    
    # Add dummy 'why_this_movie'
    final_mix["why_this_movie"] = final_mix.apply(
        lambda x: "🔥 Trending now" if x["popularity"] > 0.1 else "💎 Underrated Gem", 
        axis=1
    )
    final_mix["confidence"] = 100 # Default for trending
    
    # Shuffle the final result so it's not always Trend...Trend...Underrated
    return final_mix.sample(frac=1.0).reset_index(drop=True)
