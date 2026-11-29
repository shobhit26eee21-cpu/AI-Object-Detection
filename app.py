
import streamlit as st

st.set_page_config(
    page_title="AI Object Detection System",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI OBJECT DETECTION SYSTEM")

st.markdown(
    "### Welcome to our AI-powered Object Detection Application"
)

st.write(
    "Detect objects from images, camera photos and videos "
    "using YOLO11 Artificial Intelligence."
)

st.divider()

st.subheader("Our Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🖼️ Image Detection")
    st.write("Upload an image and detect objects.")

with col2:
    st.markdown("### 📷 Camera Detection")
    st.write("Capture a photo and detect objects.")

with col3:
    st.markdown("### 🎥 Video Detection")
    st.write("Upload a video and detect objects.")

st.divider()

st.subheader("About Project")

st.write(
    """
    This project uses YOLO11 deep learning technology
    to identify objects in images and videos.

    It displays:
    - Object names
    - Confidence scores
    - Bounding boxes
    - Total object counts
    """
)

st.success("AI Object Detection System is Ready!") 



import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
from io import BytesIO
from collections import Counter
from ultralytics import YOLO

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Object Detection System",
    page_icon="🤖",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ Settings")

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=1.00,
    value=0.40,
    step=0.05
)

st.sidebar.info("AI Model: YOLO11n")

# ---------------- HOME PAGE ----------------

st.title("🤖 AI OBJECT DETECTION SYSTEM")

st.write(
    "Welcome! Detect objects using Artificial Intelligence."
)

st.divider()

mode = st.sidebar.radio(
    "Choose Detection Mode",
    [
        "Home",
        "Image Detection",
        "Camera Detection",
        "Video Detection"
    ]
)

# ---------------- DETECTION FUNCTION ----------------

def detect_image(image):

    image_array = np.array(image.convert("RGB"))

    results = model.predict(
        source=image_array,
        conf=confidence,
        verbose=False
    )

    annotated = results[0].plot()

    annotated = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB
    )

    counts = Counter()

    for box in results[0].boxes:
        class_id = int(box.cls[0].item())
        name = model.names[class_id]
        counts[name] += 1

    return annotated, counts


# ---------------- HOME ----------------

if mode == "Home":

    st.header("Welcome to AI Object Detection")

    st.write(
        "Select a detection mode from the sidebar."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🖼️ Image")
        st.write("Upload an image.")

    with col2:
        st.subheader("📷 Camera")
        st.write("Capture a photo.")

    with col3:
        st.subheader("🎥 Video")
        st.write("Upload a video.")

    st.divider()

    st.subheader("About Our Project")

    st.write(
        """
        This application uses YOLO11 to detect
        objects through deep learning.

        Features:
        - Object identification
        - Bounding boxes
        - Confidence score
        - Object counting
        - Image and video detection
        """
    )


# ---------------- IMAGE DETECTION ----------------

elif mode == "Image Detection":

    st.header("🖼️ Image Object Detection")

    uploaded_file = st.file_uploader(
        "Upload Your Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Original Image")
        st.image(image, use_container_width=True)

        if st.button("Start Object Detection"):

            with st.spinner("Detecting Objects..."):

                output, counts = detect_image(image)

            st.success("Detection Completed!")

            st.subheader("Detected Image")
            st.image(output, use_container_width=True)

            st.subheader("Detection Results")

            total = sum(counts.values())

            st.metric("Total Objects", total)

            for name, count in counts.items():
                st.write(f"**{name}:** {count}")

            image_buffer = BytesIO()

            Image.fromarray(output).save(
                image_buffer,
                format="PNG"
            )

            st.download_button(
                "Download Detected Image",
                data=image_buffer.getvalue(),
                file_name="detected_image.png",
                mime="image/png"
            )


# ---------------- CAMERA DETECTION ----------------

elif mode == "Camera Detection":

    st.header("📷 Camera Object Detection")

    camera_photo = st.camera_input(
        "Take a Photo"
    )

    if camera_photo is not None:

        image = Image.open(camera_photo).convert("RGB")

        if st.button("Detect Camera Image"):

            with st.spinner("Detecting Objects..."):

                output, counts = detect_image(image)

            st.success("Camera Detection Completed!")

            st.image(
                output,
                caption="Detected Camera Image",
                use_container_width=True
            )

            st.subheader("Object Counts")

            st.write(dict(counts))
            st.write("Total Objects:", sum(counts.values()))

            buffer = BytesIO()

            Image.fromarray(output).save(
                buffer,
                format="PNG"
            )

            st.download_button(
                "Download Camera Result",
                data=buffer.getvalue(),
                file_name="camera_detection.png",
                mime="image/png"
            )


# ---------------- VIDEO DETECTION ----------------

elif mode == "Video Detection":

    st.header("🎥 Video Object Detection")

    video_file = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

    if video_file is not None:

        st.video(video_file)

        if st.button("Start Video Detection"):

            input_path = None
            output_path = None
            cap = None
            writer = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(video_file.getvalue())
                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error("Unable to open uploaded video.")
                    st.stop()

                fps = cap.get(cv2.CAP_PROP_FPS)

                if fps <= 0:
                    fps = 25

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if width <= 0 or height <= 0:
                    st.error("Invalid video dimensions.")
                    st.stop()

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    st.error("Unable to create output video.")
                    st.stop()

                frame_counts = Counter()

                progress = st.progress(0)

                processed = 0

                with st.spinner("Processing Video..."):

                    while True:

                        success, frame = cap.read()

                        if not success:
                            break

                        results = model.predict(
                            source=frame,
                            conf=confidence,
                            verbose=False
                        )

                        annotated = results[0].plot()

                        writer.write(annotated)

                        for box in results[0].boxes:
                            class_id = int(box.cls[0].item())
                            name = model.names[class_id]
                            frame_counts[name] += 1

                        processed += 1

                        if total_frames > 0:
                            progress.progress(
                                min(processed / total_frames, 1.0)
                            )

                cap.release()
                writer.release()

                cap = None
                writer = None

                st.success("Video Detection Completed!")

                with open(output_path, "rb") as output_file:
                    video_bytes = output_file.read()

                st.subheader("Detected Video")

                st.video(video_bytes)

                st.download_button(
                    "Download Detected Video",
                    data=video_bytes,
                    file_name="detected_video.mp4",
                    mime="video/mp4"
                )

                st.subheader("Video Detection Statistics")

                st.write("Total Processed Frames:", processed)

                st.write(
                    "Total detections across all frames:",
                    sum(frame_counts.values())
                )

                st.write("Object Counts:", dict(frame_counts))

            except Exception as error:

                st.error(f"Video processing error: {error}")

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                if output_path and os.path.exists(output_path):
                    os.remove(output_path)


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI Object Detection System | Powered by Python, YOLO11 and Streamlit"
)
