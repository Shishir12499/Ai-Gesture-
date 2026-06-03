AI Hand Gesture Detection (Streamlit)

This small Streamlit app detects hand gestures using MediaPipe and OpenCV.

Why this change
- Streamlit Cloud can fail building heavy conda/PyAV deps. The app is configured to use `requirements.txt` and the browser webcam (`st.camera_input`) which works reliably on the hosted app.

How to run locally
1. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

Local webcam testing
--------------------
If you want to test the real webcam locally (the app uses OpenCV for camera capture), install the local requirements which include `opencv-python` instead of the headless build:

```bash
python -m pip install -r requirements-local.txt
streamlit run app.py
```

This ensures OpenCV can access your system camera. If you still see issues with `cv2` or `mediapipe`, paste the traceback here and I'll help debug.

Notes about webcam options
- "Browser camera" (uses `st.camera_input`) works in both local and deployed Streamlit apps.
- "Local live camera" used `streamlit-webrtc` and requires PyAV/ffmpeg and additional system libraries. This is intentionally removed from `requirements.txt` for cloud stability. If you require server-side WebRTC, contact me and I will add guidance to enable it.

Troubleshooting
- If import errors appear for `cv2` or `mediapipe`, run the pip install command above. For local live camera testing, install `opencv-python` instead of `opencv-python-headless`:

```bash
python -m pip install opencv-python
```

- If you run into build failures on Streamlit Cloud, check the app logs and use the browser camera option.

License
- MIT
