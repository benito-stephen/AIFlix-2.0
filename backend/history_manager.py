import json
import os
from datetime import datetime

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "data", "user_history.json")

class HistoryManager:
    def __init__(self, history_file=HISTORY_FILE):
        self.history_file = history_file
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        if not os.path.exists(self.history_file):
            os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
            with open(self.history_file, 'w') as f:
                json.dump([], f)

    def load_history(self):
        """Loads the watch history from JSON."""
        try:
            with open(self.history_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def add_to_history(self, movie_data):
        """
        Adds a movie to history.
        movie_data should be a dict with at least 'title' and 'tconst' (or unique id).
        """
        history = self.load_history()
        
        # Avoid duplicates based on title (or ID if available)
        existing_titles = {item.get('title') for item in history}
        if movie_data.get('title') in existing_titles:
            return False # Already exists

        entry = {
            "title": movie_data.get('title'),
            "genres": movie_data.get('genres'),
            "rating": movie_data.get('rating'),
            "timestamp": datetime.now().isoformat()
        }
        
        history.insert(0, entry) # Add to top
        
        with open(self.history_file, 'w') as f:
            json.dump(history, f, indent=4)
        
        return True

    def clear_history(self):
        with open(self.history_file, 'w') as f:
            json.dump([], f)
        return True
