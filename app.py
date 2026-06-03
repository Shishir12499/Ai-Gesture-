import os

import numpy as np
import streamlit as st
from PIL import Image

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
except ImportError:
    av = None
    RTCConfiguration = None
    VideoProcessorBase = object
    webrtc_streamer = None

try:
    import cv2
except ImportError as error:
    cv2 = None
    CV2_IMPORT_ERROR = error
else:
    CV2_IMPORT_ERROR = None

try:
    import mediapipe as mp
except ImportError:
    mp = None


st.set_page_config(page_title="AI Hand Gesture Detection")
st.title("AI Hand Gesture Motion Detection App")

if cv2 is None:
    st.error(
        "OpenCV could not load. On Streamlit Cloud, set the app Python version "
        "to 3.11 or redeploy after installing the latest opencv-python-headless."
    )
    st.stop()

if mp is None:
    st.warning(
        "MediaPipe hand landmarks are not installed in this Python runtime, so the "
        "app is using fallback contour detection. For best finger recognition, deploy "
        "on Streamlit Cloud with Python 3.11 or 3.12."
    )
else:
    st.success("MediaPipe hand landmark detector is active.")


FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

RTC_CONFIGURATION = (
    RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    if RTCConfiguration is not None
    else None
)


def local_camera_enabled():
    return os.environ.get("ENABLE_LOCAL_CAMERA", "").lower() in {"1", "true", "yes"}


def open_local_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]

    for backend in backends:
        for camera_index in range(4):
            cap = cv2.VideoCapture(camera_index, backend)
            if cap.isOpened():
                return cap
            cap.release()

    return None


@st.cache_resource
def get_hand_detector():
    if mp is None:
        return None

    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )


def image_file_to_bgr(image_file):
    image = Image.open(image_file).convert("RGB")
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class GestureVideoProcessor(VideoProcessorBase):
    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        processed_frame, _, _ = detect_gesture(image)
        return av.VideoFrame.from_ndarray(processed_frame, format="bgr24")


def landmark_point(landmarks, index):
    point = landmarks[index]
    return np.array([point.x, point.y, point.z], dtype=np.float32)


def joint_angle(first, middle, last):
    first_vector = first - middle
    last_vector = last - middle
    first_length = np.linalg.norm(first_vector)
    last_length = np.linalg.norm(last_vector)

    if first_length == 0 or last_length == 0:
        return 0

    cosine = np.dot(first_vector, last_vector) / (first_length * last_length)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def finger_is_open(landmarks, mcp_idx, pip_idx, dip_idx, tip_idx):
    wrist = landmark_point(landmarks, 0)
    mcp = landmark_point(landmarks, mcp_idx)
    pip = landmark_point(landmarks, pip_idx)
    dip = landmark_point(landmarks, dip_idx)
    tip = landmark_point(landmarks, tip_idx)

    palm_size = max(np.linalg.norm(landmark_point(landmarks, 9) - wrist), 0.001)
    tip_reaches_out = np.linalg.norm(tip - wrist) > np.linalg.norm(pip - wrist) + (
        palm_size * 0.08
    )
    finger_is_straight = joint_angle(mcp, pip, dip) > 145 and joint_angle(
        pip, dip, tip
    ) > 145

    return tip_reaches_out and finger_is_straight


def thumb_is_open(landmarks):
    wrist = landmark_point(landmarks, 0)
    thumb_cmc = landmark_point(landmarks, 1)
    thumb_mcp = landmark_point(landmarks, 2)
    thumb_ip = landmark_point(landmarks, 3)
    thumb_tip = landmark_point(landmarks, 4)
    index_mcp = landmark_point(landmarks, 5)

    palm_size = max(np.linalg.norm(landmark_point(landmarks, 9) - wrist), 0.001)
    thumb_reaches_out = np.linalg.norm(thumb_tip - wrist) > np.linalg.norm(
        thumb_ip - wrist
    ) + (palm_size * 0.04)
    thumb_is_straight = joint_angle(thumb_cmc, thumb_mcp, thumb_ip) > 135 and joint_angle(
        thumb_mcp, thumb_ip, thumb_tip
    ) > 135
    away_from_palm = np.linalg.norm(thumb_tip - index_mcp) > palm_size * 0.45

    return thumb_reaches_out and thumb_is_straight and away_from_palm


def count_landmark_fingers(hand_landmarks):
    landmarks = hand_landmarks.landmark

    fingers = int(thumb_is_open(landmarks))
    fingers += int(finger_is_open(landmarks, 5, 6, 7, 8))
    fingers += int(finger_is_open(landmarks, 9, 10, 11, 12))
    fingers += int(finger_is_open(landmarks, 13, 14, 15, 16))
    fingers += int(finger_is_open(landmarks, 17, 18, 19, 20))

    return fingers


def gesture_from_total_fingers(finger_count, hand_count):
    if hand_count == 0:
        return "No Hand"
    if finger_count == 0:
        return "Fist"
    if finger_count == 1:
        return "1 Finger"
    return f"{finger_count} Fingers"


def draw_gesture_label(output, gesture):
    cv2.putText(
        output,
        gesture,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 255, 0),
        3,
    )


def detect_gesture_with_landmarks(frame):
    hand_detector = get_hand_detector()
    if hand_detector is None:
        return None

    output = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.process(rgb)

    if not result.multi_hand_landmarks:
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        return output, mask, "No Hand"

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    total_fingers = 0

    for hand_landmarks in result.multi_hand_landmarks:
        total_fingers += count_landmark_fingers(hand_landmarks)

        points = np.array(
            [
                (int(point.x * frame.shape[1]), int(point.y * frame.shape[0]))
                for point in hand_landmarks.landmark
            ],
            dtype=np.int32,
        )
        hull = cv2.convexHull(points)
        cv2.fillConvexPoly(mask, hull, 255)

        mp.solutions.drawing_utils.draw_landmarks(
            output,
            hand_landmarks,
            mp.solutions.hands.HAND_CONNECTIONS,
        )

    gesture = gesture_from_total_fingers(total_fingers, len(result.multi_hand_landmarks))
    draw_gesture_label(output, gesture)
    return output, mask, gesture


def remove_face_regions(frame, mask):
    if FACE_CASCADE.empty():
        return mask

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )

    clean_mask = mask.copy()
    height, width = clean_mask.shape[:2]
    for x, y, w, h in faces:
        padding_x = int(w * 0.25)
        padding_y = int(h * 0.35)
        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)
        x2 = min(width, x + w + padding_x)
        y2 = min(height, y + h + padding_y)
        cv2.rectangle(clean_mask, (x1, y1), (x2, y2), 0, -1)

    return clean_mask


def build_hand_mask(frame):
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    ycrcb_mask = cv2.inRange(ycrcb, np.array([0, 135, 85]), np.array([255, 180, 135]))
    hsv_mask = cv2.inRange(hsv, np.array([0, 25, 45]), np.array([25, 180, 255]))
    mask = cv2.bitwise_and(ycrcb_mask, hsv_mask)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = remove_face_regions(frame, mask)
    return cv2.GaussianBlur(mask, (5, 5), 0)


def is_likely_hand_contour(contour, frame_shape):
    area = cv2.contourArea(contour)
    if area < 3500:
        return False

    frame_area = frame_shape[0] * frame_shape[1]
    if area > frame_area * 0.45:
        return False

    x, y, w, h = cv2.boundingRect(contour)
    if w == 0 or h == 0:
        return False

    aspect_ratio = w / h
    extent = area / (w * h)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area else 0

    return 0.18 <= aspect_ratio <= 2.2 and 0.18 <= extent <= 0.9 and solidity >= 0.35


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


def gesture_from_count(finger_count, contour_area, hull_area, hand_count=1):
    if contour_area < 3500:
        return "No Hand"

    solidity = contour_area / hull_area if hull_area else 0
    if finger_count == 0 and hand_count == 1 and solidity > 0.78:
        return "Fist"
    if finger_count == 1:
        return "1 Finger"
    return f"{finger_count} Fingers"


def detect_gesture(frame):
    landmark_detection = detect_gesture_with_landmarks(frame)
    if landmark_detection is not None:
        return landmark_detection

    output = frame.copy()
    mask = build_hand_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hand_contours = [
        contour for contour in contours if is_likely_hand_contour(contour, frame.shape)
    ]

    if not hand_contours:
        return output, mask, "No Hand"

    hand_contours = sorted(hand_contours, key=cv2.contourArea, reverse=True)[:2]
    total_fingers = 0
    total_area = 0
    total_hull_area = 0

    for contour in hand_contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < 3500:
            continue

        hull_points = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull_points)
        fingers = count_fingers(contour)
        total_fingers += fingers
        total_area += contour_area
        total_hull_area += hull_area

        cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
        cv2.drawContours(output, [hull_points], -1, (255, 0, 0), 2)

    if total_area < 3500:
        return output, mask, "No Hand"

    gesture = gesture_from_count(
        total_fingers,
        total_area,
        total_hull_area,
        hand_count=len(hand_contours),
    )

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


input_options = ["Local live camera", "Browser camera", "Upload image"]
if local_camera_enabled():
    input_options.append("OpenCV local camera")

source = st.radio(
    "Input",
    input_options,
    horizontal=True,
)

if source == "Local live camera":
    if webrtc_streamer is None:
        st.error(
            "Live camera dependency is missing. Redeploy after installing "
            "streamlit-webrtc from requirements.txt."
        )
    else:
        webrtc_streamer(
            key="gesture-live-camera",
            video_processor_factory=GestureVideoProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

elif source == "Browser camera":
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
    st.info(
        "This mode only works when the app is running on your own computer. "
        "For Streamlit Cloud, use Local live camera."
    )
    run = st.checkbox("Start local camera")
    frame_window = st.empty()
    metric_slot = st.empty()

    if run:
        cap = open_local_camera()

        if cap is None:
            st.error(
                "Camera not found on this machine. Close other camera apps, check camera "
                "permission, or use Browser camera."
            )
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
