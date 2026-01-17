import requests
import streamlit as st

# Placeholder for when no image is found or no key provided
PLACEHOLDER_IMAGE = "https://images.unsplash.com/photo-1536440136628-849c177e76a1?auto=format&fit=crop&w=500&q=60"

class ImageFetcher:
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.base_url = "http://www.omdbapi.com/"

    def fetch_poster(self, title):
        """
        Fetches the poster URL for a given movie title.
        Returns PLACEHOLDER_IMAGE if not found or error.
        """
        if not self.api_key:
            return PLACEHOLDER_IMAGE

        try:
            # Basic search by title
            params = {
                "apikey": self.api_key,
                "t": title
            }
            response = requests.get(self.base_url, params=params, timeout=3)
            data = response.json()

            if data.get("Response") == "True" and data.get("Poster") != "N/A":
                return data.get("Poster")
            
            return PLACEHOLDER_IMAGE

        except Exception as e:
            # Fail silently to placeholder to avoid UI clutter
            return PLACEHOLDER_IMAGE
