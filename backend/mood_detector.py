import cv2
import numpy as np
from collections import Counter
from deepface import DeepFace

# ----------------------------
# EMOTION → MOOD MAP
# ----------------------------
EMOTION_MAP = {
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fear",
    "surprise": "exciting", # Surprise map to exciting
    "neutral": "neutral",
    "disgust": "angry"
}

def preprocess_image(image):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) 
    to improve local contrast and face detection in poor lighting.
    """
    try:
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            return final
    except Exception:
        pass
    return image

# ----------------------------
# STREAMLIT CAMERA MOOD DETECTION
# ----------------------------
def detect_mood_from_camera(camera_image):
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
    
    # Improve image quality
    frame = preprocess_image(frame)

    try:
        # Use DeepFace's internal robust detection (backend='opencv' or 'ssd')
        # 'ssd' is generally better/faster than Haar, 'opencv' is default Haar-based in DeepFace but managed better
        # We will iterate a few times to ensure stability or just take the best confidence.
        # Since we want speed for UI, we do one robust pass.
        
        objs = DeepFace.analyze(
            img_path=frame,
            actions=["emotion"],
            detector_backend="opencv", # faster than mtcnn, decent accuracy
            enforce_detection=True,
            align=True
        )
        
        if not objs:
            return None
            
        # DeepFace returns a list (one for each face), we take the first/largest
        result = objs[0]
        
        emotion_scores = result["emotion"]
        dominant_emotion = result["dominant_emotion"]
        confidence = emotion_scores[dominant_emotion]
        
        # Threshold logic
        # 1. Fear often misclassified. Increase threshold.
        if dominant_emotion == "fear" and confidence < 50: # confidence is 0-100 in DeepFace result dict sometimes, check
             # double check if scores are normalized. Usually they sum to 100.
             dominant_emotion = "neutral"

        # 2. General confidence check
        if confidence < 25:
             dominant_emotion = "neutral"

        return EMOTION_MAP.get(dominant_emotion, "neutral")

    except ValueError:
        # Face not detected
        return None
    except Exception as e:
        print(f"Mood detection error: {e}")
        return None






