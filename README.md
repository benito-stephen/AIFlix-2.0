# AIFlix 2.0 - AI Mood-Based Recommendation System 🎬

AIFlix is an advanced AI-powered content recommendation engine that understands your mood, taste, and viewing history to suggest the perfect Movies and TV Series. It combines **Computer Vision** (for emotion detection) and **Semantic NLP** (for plot understanding) into a premium, modern interface.

## 🚀 Key Features

### 🧠 Smart Personalization
- **Semantic Understanding**: Type distinct queries like *"80s sci-fi with aliens"* or *"funny romantic comedy"* and the AI understands the nuance beyond just keywords.
- **Mood Awareness**: Detects 10+ specific moods (e.g., *Exciting, Inspiring, Suspenseful*) manually or via camera.
- **History Boosting**: Analyzes your watch history to find semantically similar content ("More like this") while filtering out duplicates.
- **Context Refinement**: Prioritizes your specific text description over generic mood settings when you have a clear idea in mind.

### 🍱 Content & Discovery
- **Multi-Format**: Supports both **Movies** and **TV Series**.
- **Trending & Gems**: A dedicated "Trending" section that mixes **Global Blockbusters** (80%) with **Underrated Masterpieces** (20%).
- **Real Posters**: Integrated **OMDB API** to fetch high-quality movie posters.

### 🎨 Premium Experience
- **Modern UI**: Glassmorphism design, gradient headers, and interactive hover cards.
- **Explanations**: Natural language explanations for *why* a movie was suggested (e.g., "Perfect for a good laugh", "Spine-chilling choice").

---

## 🛠️ Tech Stack & Architecture

- **Frontend**: Streamlit (with Custom CSS/HTML).
- **AI/ML Core**:
    - **Sentence-Transformers** (`all-mpnet-base-v2`) for semantic embeddings.
    - **DeepFace** (OpenCV backend) for real-time facial emotion recognition.
    - **Scikit-Learn** for cosine similarity calculations.
- **Data**: IMDb Dataset (Cleaned & Embedded).
- **APIs**: OMDB API (for visual assets).

---

## ⚙️ Installation & Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure API Key** (Optional but Recommended):
    - Get a free key from [OMDB API](https://www.omdbapi.com/apikey.aspx).
    - Open `backend/config.py` and set:
      ```python
      OMDB_API_KEY = "your_key_here"
      ```

3.  **Run the App**:
    ```bash
    streamlit run backend/app.py
    ```

---

## 📂 Project Structure

- `backend/app.py`: Main application entry point (Frontend logic).
- `backend/recommender.py`: Core recommendation engine (Embeddings, Scoring, Filtering).
- `backend/mood_detector.py`: Computer Vision logic for emotion detection.
- `backend/image_fetcher.py`: Service to fetch posters from OMDB.
- `backend/history_manager.py`: Manages user watch history (JSON-based persistence).
- `backend/data/`: Stores the dataset (`imdb_movies_clean.csv`) and pre-computed embeddings (`.npy`).
- `notebook.ipynb`: Jupyter notebook demonstrating the data pipeline and core algorithms.
