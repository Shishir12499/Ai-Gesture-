import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image


st.set_page_config(page_title="AI Gesture Detection", page_icon=":raised_hand:", layout="centered")

st.title("AI Gesture Detection")
st.caption("Capture or upload an image to detect hand landmarks and a simple gesture.")


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


@st.cache_resource
def load_hands_model():
    return mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.6,
    )


def resize_for_detection(image, max_size=960):
    image = image.convert("RGB")
    width, height = image.size
    largest_side = max(width, height)

    if largest_side <= max_size:
        return image

    scale = max_size / largest_side
    new_size = (int(width * scale), int(height * scale))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def count_raised_fingers(hand_landmarks, handedness_label):
    landmarks = hand_landmarks.landmark

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    raised = 0

    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            raised += 1

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    if handedness_label == "Right":
        if thumb_tip.x < thumb_ip.x:
            raised += 1
    else:
        if thumb_tip.x > thumb_ip.x:
            raised += 1

    return raised


def gesture_name(finger_count):
    gestures = {
        0: "Fist",
        1: "One finger",
        2: "Two fingers",
        3: "Three fingers",
        4: "Four fingers",
        5: "Open palm",
    }
    return gestures.get(finger_count, "Unknown")


def process_image(image):
    image = resize_for_detection(image)
    image_rgb = np.array(image)
    annotated = image_rgb.copy()
    hands = load_hands_model()

    results = hands.process(image_rgb)

    detections = []
    if not results.multi_hand_landmarks:
        return annotated, detections

    for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
        handedness = results.multi_handedness[index].classification[0].label
        fingers = count_raised_fingers(hand_landmarks, handedness)
        detections.append(
            {
                "hand": handedness,
                "fingers": fingers,
                "gesture": gesture_name(fingers),
            }
        )

        mp_drawing.draw_landmarks(
            annotated,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )

    return annotated, detections


source = st.radio(
    "Image source",
    ["Camera", "Upload"],
    horizontal=True,
)

image_file = None
if source == "Camera":
    image_file = st.camera_input("Take a hand photo")
else:
    image_file = st.file_uploader("Upload a hand image", type=["jpg", "jpeg", "png"])

if image_file is None:
    st.info("Use Chrome's camera permission prompt, then capture or upload a hand image.")
    st.stop()

image = Image.open(image_file)
annotated_image, detections = process_image(image)

st.image(annotated_image, caption="Detection result", use_container_width=True)

if not detections:
    st.warning("No hand detected. Try better lighting and keep your hand fully visible.")
else:
    for detection in detections:
        st.success(
            f"{detection['hand']} hand: {detection['gesture']} "
            f"({detection['fingers']} raised finger(s))"
        )
