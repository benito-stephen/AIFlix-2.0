import cv2
import numpy as np
from deepface import DeepFace

print("Loading DeepFace pretrained emotion model...")

# Warm-up (load model once)
DeepFace.analyze(
    img_path=np.zeros((48, 48, 3), dtype=np.uint8),
    actions=["emotion"],
    enforce_detection=False
)

def analyze_emotion(face_img):
    """
    face_img: cropped face (BGR OpenCV image)
    returns: (emotion, confidence)
    """
    try:
        # Convert BGR → RGB
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

        result = DeepFace.analyze(
            img_path=face_img,
            actions=["emotion"],
            enforce_detection=False
        )

        if isinstance(result, list):
            emotion_scores = result[0]["emotion"]
        else:
            emotion_scores = result["emotion"]

        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        confidence = emotion_scores[dominant_emotion] / 100.0

        return dominant_emotion, confidence

    except Exception as e:
        return None, 0.0

