import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ----------------------------
# PATHS
# ----------------------------
DATA_PATH = "data/imdb_movies_clean.csv"
EMBEDDINGS_PATH = "data/imdb_embeddings.npy"

# ----------------------------
# LOAD DATA
# ----------------------------
print("Loading IMDb clean dataset...")
df = pd.read_csv(DATA_PATH)

# Safety check
df = df.dropna(subset=["semantic_text"])
df["semantic_text"] = df["semantic_text"].astype(str)

print(f"Total titles for embedding: {len(df)}")

# ----------------------------
# LOAD MODEL
# ----------------------------
print("Loading sentence transformer model...")
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# ----------------------------
# CREATE EMBEDDINGS (BATCHED)
# ----------------------------
print("Creating embeddings...")
embeddings = model.encode(
    df["semantic_text"].tolist(),
    batch_size=64,
    show_progress_bar=True
)

# ----------------------------
# SAVE EMBEDDINGS
# ----------------------------
np.save(EMBEDDINGS_PATH, embeddings)

print(f"Embeddings saved to {EMBEDDINGS_PATH}")
