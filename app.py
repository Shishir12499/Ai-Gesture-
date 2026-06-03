import streamlit as st
import cv2
import mediapipe as mp
import numpy as np

st.title("AI Hand Gesture Motion Detection App")

run = st.checkbox("Start Camera")
FRAME_WINDOW = st.image([])

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
def count_fingers(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    count = 0

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        count += 1

    # Other fingers
    for tip in finger_tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            count += 1

    return count

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera not found")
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
                    mp_hands.HAND_CONNECTIONS
                )

                fingers = count_fingers(hand_landmarks)

                if fingers == 0:
                    gesture = "Fist"
                elif fingers == 1:
                    gesture = "One Finger"
                elif fingers == 2:
                    gesture = "Peace"
                elif fingers == 5:
                    gesture = "Open Palm"
                else:
                    gesture = f"{fingers} Fingers"

        cv2.putText(
            frame,
            gesture,
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3
        )

        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

cap.release()