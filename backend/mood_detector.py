import cv2
import numpy as np
from collections import Counter
from deepface import DeepFace

# ----------------------------
# FACE DETECTOR
# ----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ----------------------------
# EMOTION → MOOD MAP
# ----------------------------
EMOTION_MAP = {
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fear",
    "surprise": "happy",
    "neutral": "neutral",
    "disgust": "angry"
}

# ----------------------------
# STREAMLIT CAMERA MOOD DETECTION
# ----------------------------
def detect_mood_from_camera(camera_image, sample_votes=5):
    """
    camera_image: Streamlit UploadedFile from st.camera_input
    returns: final mood string or None
    """

    if camera_image is None:
        return None

    # Convert Streamlit image → OpenCV image
    image_bytes = camera_image.getvalue()
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return None

    detected_emotions = []

    try:
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        if len(faces) == 0:
            return None

        # Take largest face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_img = frame[y:y + h, x:x + w]

        # Run DeepFace multiple times for stability
        for _ in range(sample_votes):
            result = DeepFace.analyze(
                face_img,
                actions=["emotion"],
                enforce_detection=False
            )

            emotion_scores = result[0]["emotion"]
            dominant_emotion = max(emotion_scores, key=emotion_scores.get)
            confidence = emotion_scores[dominant_emotion] / 100.0

            # Ignore weak fear predictions
            if dominant_emotion == "fear" and confidence < 0.6:
                dominant_emotion = "neutral"

            detected_emotions.append(dominant_emotion)

        # ----------------------------
        # MAJORITY VOTING
        # ----------------------------
        emotion_counts = Counter(detected_emotions)
        final_emotion = emotion_counts.most_common(1)[0][0]

        # Stability check
        if emotion_counts[final_emotion] < sample_votes * 0.4:
            final_emotion = "neutral"

        return EMOTION_MAP.get(final_emotion, "neutral")

    except Exception as e:
        print("Mood detection error:", e)
        return None





