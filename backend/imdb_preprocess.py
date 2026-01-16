import pandas as pd
from tqdm import tqdm

# ----------------------------
# PATHS
# ----------------------------
IMDB_RAW_PATH = "data/imdb_raw/"
OUTPUT_PATH = "data/imdb_movies_clean.csv"

# ----------------------------
#  LOAD BASIC TITLE DATA
# ----------------------------
print("Loading title.basics...")
basics = pd.read_csv(
    IMDB_RAW_PATH + "title.basics.tsv.gz",
    sep="\t",
    low_memory=False
)

# Keep only movies and TV series
basics = basics[basics["titleType"].isin(["movie", "tvSeries"])]

# Remove adult content
basics = basics[basics["isAdult"] == 0]

# Keep important columns
basics = basics[[
    "tconst", "primaryTitle", "titleType", "genres"
]]

print("Titles after filtering:", len(basics))

# ----------------------------
#  LOAD RATINGS
# ----------------------------
print("Loading title.ratings...")
ratings = pd.read_csv(
    IMDB_RAW_PATH + "title.ratings.tsv.gz",
    sep="\t"
)

# Merge ratings
movies = basics.merge(ratings, on="tconst", how="left")

# Fill missing ratings
movies["averageRating"] = movies["averageRating"].fillna(0)
movies["numVotes"] = movies["numVotes"].fillna(0)

print("Ratings merged")

# ----------------------------
#  LIMIT DATASET SIZE (IMPORTANT)
# ----------------------------
# Keep top 30k titles by popularity
movies = movies.sort_values(
    by="numVotes", ascending=False
).head(30000)

print("Titles after limiting:", len(movies))
# ----------------------------
# LOAD ACTOR NAME MAPPING
# ----------------------------
print("Loading name.basics (actor names)...")

names = pd.read_csv(
    IMDB_RAW_PATH + "name.basics.tsv.gz",
    sep="\t",
    usecols=["nconst", "primaryName"],
    low_memory=False
)

name_map = dict(zip(names["nconst"], names["primaryName"]))

print("Actor names loaded")

# ----------------------------
# LOAD PRINCIPALS (CAST) SAFELY
# ----------------------------
print("Loading title.principals in chunks...")

actor_rows = []

needed_titles = set(movies["tconst"])

chunk_iter = pd.read_csv(
    IMDB_RAW_PATH + "title.principals.tsv.gz",
    sep="\t",
    chunksize=200_000,
    low_memory=False
)

for chunk in chunk_iter:
    # Keep only actors
    chunk = chunk[chunk["category"].isin(["actor", "actress"])]

    # Keep only needed titles
    chunk = chunk[chunk["tconst"].isin(needed_titles)]

    if not chunk.empty:
        actor_rows.append(chunk)

principals = pd.concat(actor_rows, ignore_index=True)

# Sort by billing order
principals = principals.sort_values(
    by=["tconst", "ordering"]
)

# Keep top 3 actors per title
top_actors = (
    principals
    .groupby("tconst")
    .head(3)
)

print("Principals filtered safely")


# Map actor IDs to names
top_actors["actor_name"] = top_actors["nconst"].map(name_map)

# Aggregate actors into one string
actors_df = (
    top_actors
    .groupby("tconst")["actor_name"]
    .apply(lambda x: " ".join(x.dropna()))
    .reset_index()
)

# Merge actors into movies
movies = movies.merge(actors_df, on="tconst", how="left")
movies["actor_name"] = movies["actor_name"].fillna("")

print("Actors added")
# ----------------------------
# LOAD CREW (DIRECTOR & WRITER)
# ----------------------------
print("Loading title.crew...")

crew = pd.read_csv(
    IMDB_RAW_PATH + "title.crew.tsv.gz",
    sep="\t",
    low_memory=False
)

# Keep only required titles
crew = crew[crew["tconst"].isin(movies["tconst"])]

print("Crew loaded")
def ids_to_names(id_string):
    """
    Convert IMDb ID string like 'nm0000233,nm0000456'
    into readable names using name_map
    """
    if pd.isna(id_string):
        return ""
    ids = id_string.split(",")
    names = [name_map.get(i, "") for i in ids]
    return " ".join([n for n in names if n])


# Map director & writer names
crew["director_name"] = crew["directors"].apply(ids_to_names)
crew["writer_name"] = crew["writers"].apply(ids_to_names)

# Keep only required columns
crew = crew[["tconst", "director_name", "writer_name"]]

print("Director & writer names mapped")
# Merge crew info
movies = movies.merge(crew, on="tconst", how="left")

movies["director_name"] = movies["director_name"].fillna("")
movies["writer_name"] = movies["writer_name"].fillna("")

print("Crew added")
# ----------------------------
# HANDLE EPISODES (SERIES LEVEL)
# ----------------------------
print("Loading title.episode...")

episodes = pd.read_csv(
    IMDB_RAW_PATH + "title.episode.tsv.gz",
    sep="\t",
    low_memory=False
)

print("Episode data loaded")
# Count episodes per series
episode_counts = (
    episodes
    .groupby("parentTconst")
    .size()
    .reset_index(name="episode_count")
)

# Rename for merge
episode_counts.rename(
    columns={"parentTconst": "tconst"},
    inplace=True
)

print("Episode counts calculated")
# Merge episode count into movies
movies = movies.merge(
    episode_counts,
    on="tconst",
    how="left"
)

# Fill NaN for movies (they have no episodes)
movies["episode_count"] = movies["episode_count"].fillna(0).astype(int)

print("Episodes handled (series-level)")
# ----------------------------
# HANDLE AKAS (REGION AWARENESS)
# ----------------------------
print("Loading title.akas...")

akas = pd.read_csv(
    IMDB_RAW_PATH + "title.akas.tsv.gz",
    sep="\t",
    usecols=["titleId", "region"],
    low_memory=False
)

print("AKAS loaded")
# Keep only titles we already selected
akas = akas[akas["titleId"].isin(movies["tconst"])]

# Drop missing regions
akas = akas.dropna(subset=["region"])

print("AKAS filtered")
# Aggregate regions into one string
region_df = (
    akas
    .groupby("titleId")["region"]
    .apply(lambda x: " ".join(sorted(set(x))))
    .reset_index()
)

# Rename for merge
region_df.rename(
    columns={"titleId": "tconst", "region": "regions"},
    inplace=True
)

print("Regions aggregated")
# Merge regions into movies
movies = movies.merge(region_df, on="tconst", how="left")
movies["regions"] = movies["regions"].fillna("")

print("Regions added")
# ----------------------------
# BUILD SEMANTIC TEXT
# ----------------------------
print("Building semantic text...")

def build_semantic_text(row):
    parts = []

    # Title
    parts.append(f"Title: {row['primaryTitle']}.")

    # Genres
    if row["genres"] and row["genres"] != "\\N":
        parts.append(f"Genres: {row['genres'].replace(',', ' ')}.")

    # Actors
    if row["actor_name"]:
        parts.append(f"Starring {row['actor_name']}.")

    # Director
    if row["director_name"]:
        parts.append(f"Directed by {row['director_name']}.")

    # Writer
    if row["writer_name"]:
        parts.append(f"Written by {row['writer_name']}.")

    # Series info
    if row["titleType"] == "tvSeries" and row["episode_count"] > 0:
        parts.append(f"This is a TV series with {row['episode_count']} episodes.")
    parts.append("Emotional tone varies by genre and storytelling style.")

    return " ".join(parts)


movies["semantic_text"] = movies.apply(build_semantic_text, axis=1)

print("Semantic text created")
# ----------------------------
# FINAL CLEANUP
# ----------------------------

# Normalize popularity (0–1)
movies["popularity"] = movies["numVotes"] / movies["numVotes"].max()

# Age rating logic (safe default)
# Movies & series already filtered for non-adult content
movies["age_rating"] = movies["titleType"].apply(
    lambda x: 13 if x == "tvSeries" else 0
)


print("Final features prepared")
# ----------------------------
# SAVE FINAL DATASET
# ----------------------------
final_columns = [
    "tconst",
    "primaryTitle",
    "titleType",
    "genres",
    "regions",
    "averageRating",
    "numVotes",
    "popularity",
    "age_rating",
    "episode_count",
    "semantic_text"
]

movies[final_columns].to_csv(OUTPUT_PATH, index=False)

print(f"Final dataset saved to {OUTPUT_PATH}")
