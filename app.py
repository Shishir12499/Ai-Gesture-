from math import acos, degrees, sqrt

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image


st.set_page_config(page_title="AI Hand Gesture Detection")
st.title("AI Hand Gesture Motion Detection App")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def landmark_distance(first, second):
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def joint_angle(first, middle, last):
    first_vector = (
        first.x - middle.x,
        first.y - middle.y,
        first.z - middle.z,
    )
    last_vector = (
        last.x - middle.x,
        last.y - middle.y,
        last.z - middle.z,
    )
    dot = sum(a * b for a, b in zip(first_vector, last_vector))
    first_length = sqrt(sum(value * value for value in first_vector))
    last_length = sqrt(sum(value * value for value in last_vector))

    if first_length == 0 or last_length == 0:
        return 0

    cosine = dot / (first_length * last_length)
    cosine = max(-1, min(1, cosine))
    return degrees(acos(cosine))


def is_finger_open(landmarks, mcp, pip, dip, tip):
    wrist = landmarks[0]
    tip_distance = landmark_distance(wrist, landmarks[tip])
    pip_distance = landmark_distance(wrist, landmarks[pip])
    pip_angle = joint_angle(landmarks[mcp], landmarks[pip], landmarks[dip])
    dip_angle = joint_angle(landmarks[pip], landmarks[dip], landmarks[tip])

    return tip_distance > pip_distance * 1.08 and pip_angle > 135 and dip_angle > 140


def is_thumb_extended_for_palm(landmarks):
    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    return (
        joint_angle(landmarks[2], thumb_ip, thumb_tip) > 135
        and landmark_distance(wrist, thumb_tip)
        > landmark_distance(wrist, thumb_ip) * 1.03
    )


def count_fingers(hand_landmarks):
    landmarks = hand_landmarks.landmark

    fingers = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]

    open_fingers = [
        is_finger_open(landmarks, mcp, pip, dip, tip)
        for mcp, pip, dip, tip in fingers
    ]

    count = sum(open_fingers)

    if all(open_fingers) and is_thumb_extended_for_palm(landmarks):
        return 5

    return count


def gesture_from_count(finger_count):
    if finger_count == 0:
        return "Fist"
    if finger_count == 5:
        return "Open Palm (5 Fingers)"
    if finger_count == 1:
        return "1 Finger"
    return f"{finger_count} Fingers"


def detect_gesture(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        result = hands.process(rgb_frame)

    gesture = "No Hand"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
            )
            fingers = count_fingers(hand_landmarks)
            gesture = gesture_from_count(fingers)

    cv2.putText(
        frame,
        gesture,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 255, 0),
        3,
    )

    return frame, gesture


def image_file_to_bgr(image_file):
    image = Image.open(image_file).convert("RGB")
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


source = st.radio(
    "Input",
    ["Browser camera", "Upload image", "Local live camera"],
    horizontal=True,
)

if source == "Browser camera":
    photo = st.camera_input("Camera")

    if photo:
        frame = image_file_to_bgr(photo)
        processed_frame, gesture = detect_gesture(frame)
        st.metric("Gesture", gesture)
        st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), channels="RGB")

elif source == "Upload image":
    upload = st.file_uploader("Image", type=["jpg", "jpeg", "png"])

    if upload:
        frame = image_file_to_bgr(upload)
        processed_frame, gesture = detect_gesture(frame)
        st.metric("Gesture", gesture)
        st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), channels="RGB")

else:
    run = st.checkbox("Start local camera")
    frame_window = st.empty()

    if run:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Camera not found on this machine")
        else:
            try:
                with mp_hands.Hands(
                    max_num_hands=1,
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.7,
                ) as hands:
                    while run:
                        ret, frame = cap.read()
                        if not ret:
                            st.error("Camera frame could not be read")
                            break

                        frame = cv2.flip(frame, 1)
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        result = hands.process(rgb)
                        gesture = "No Hand"

                        if result.multi_hand_landmarks:
                            for hand_landmarks in result.multi_hand_landmarks:
                                mp_draw.draw_landmarks(
                                    frame,
                                    hand_landmarks,
                                    mp_hands.HAND_CONNECTIONS,
                                )
                                fingers = count_fingers(hand_landmarks)
                                gesture = gesture_from_count(fingers)

                        cv2.putText(
                            frame,
                            gesture,
                            (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.5,
                            (0, 255, 0),
                            3,
                        )

                        frame_window.image(
                            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                            channels="RGB",
                        )
            finally:
                cap.release()
