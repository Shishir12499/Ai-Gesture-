import cv2
import numpy as np
import streamlit as st
from PIL import Image


st.set_page_config(page_title="AI Hand Gesture Detection")
st.title("AI Hand Gesture Motion Detection App")


def image_file_to_bgr(image_file):
    image = Image.open(image_file).convert("RGB")
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def build_hand_mask(frame):
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    ycrcb_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    hsv_mask_1 = cv2.inRange(hsv, np.array([0, 20, 40]), np.array([25, 255, 255]))
    hsv_mask_2 = cv2.inRange(hsv, np.array([160, 20, 40]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(ycrcb_mask, cv2.bitwise_or(hsv_mask_1, hsv_mask_2))

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cv2.GaussianBlur(mask, (5, 5), 0)


def angle_between(start, far, end):
    first = np.linalg.norm(start - far)
    second = np.linalg.norm(end - far)
    opposite = np.linalg.norm(start - end)

    if first == 0 or second == 0:
        return 180

    cosine = (first * first + second * second - opposite * opposite) / (2 * first * second)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def count_fingers(contour):
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 4:
        return 0

    defects = cv2.convexityDefects(contour, hull_indices)
    if defects is None:
        return 0

    valid_gaps = 0
    for defect in defects:
        start_idx, end_idx, far_idx, depth = defect[0]
        start = contour[start_idx][0]
        end = contour[end_idx][0]
        far = contour[far_idx][0]

        if depth > 9000 and angle_between(start, far, end) < 85:
            valid_gaps += 1

    return min(valid_gaps + 1, 5) if valid_gaps else 0


def gesture_from_count(finger_count, contour_area, hull_area):
    if contour_area < 3500:
        return "No Hand"

    solidity = contour_area / hull_area if hull_area else 0
    if finger_count == 0 and solidity > 0.78:
        return "Fist"
    if finger_count >= 5:
        return "Open Palm (5 Fingers)"
    if finger_count == 1:
        return "1 Finger"
    return f"{finger_count} Fingers"


def detect_gesture(frame):
    output = frame.copy()
    mask = build_hand_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return output, mask, "No Hand"

    contour = max(contours, key=cv2.contourArea)
    contour_area = cv2.contourArea(contour)

    if contour_area < 3500:
        return output, mask, "No Hand"

    hull_points = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull_points)
    fingers = count_fingers(contour)
    gesture = gesture_from_count(fingers, contour_area, hull_area)

    cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
    cv2.drawContours(output, [hull_points], -1, (255, 0, 0), 2)
    cv2.putText(
        output,
        gesture,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 255, 0),
        3,
    )
    return output, mask, gesture


source = st.radio(
    "Input",
    ["Browser camera", "Upload image", "Local live camera"],
    horizontal=True,
)

if source == "Browser camera":
    photo = st.camera_input("Camera")

    if photo:
        frame = image_file_to_bgr(photo)
        processed_frame, mask, gesture = detect_gesture(frame)
        st.metric("Gesture", gesture)
        st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), channels="RGB")
        with st.expander("Detection mask"):
            st.image(mask, channels="GRAY")

elif source == "Upload image":
    upload = st.file_uploader("Image", type=["jpg", "jpeg", "png"])

    if upload:
        frame = image_file_to_bgr(upload)
        processed_frame, mask, gesture = detect_gesture(frame)
        st.metric("Gesture", gesture)
        st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), channels="RGB")
        with st.expander("Detection mask"):
            st.image(mask, channels="GRAY")

else:
    run = st.checkbox("Start local camera")
    frame_window = st.empty()
    metric_slot = st.empty()

    if run:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Camera not found on this machine")
        else:
            try:
                while run:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Camera frame could not be read")
                        break

                    frame = cv2.flip(frame, 1)
                    processed_frame, _, gesture = detect_gesture(frame)
                    metric_slot.metric("Gesture", gesture)
                    frame_window.image(
                        cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                    )
            finally:
                cap.release()
