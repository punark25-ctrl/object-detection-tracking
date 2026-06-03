import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile

st.set_page_config(
    page_title="Object Detection and Tracking",
    page_icon="🎯"
)

st.title("🎯 Object Detection and Tracking")

uploaded_file = st.file_uploader(
    "Upload a Video",
    type=["mp4", "avi", "mov"]
)

model = YOLO("yolov8n.pt")

if uploaded_file is not None:

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())

    cap = cv2.VideoCapture(temp_file.name)

    stframe = st.empty()

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        results = model.track(
            frame,
            persist=True
        )

        annotated_frame = results[0].plot()

        stframe.image(
            annotated_frame,
            channels="BGR",
            use_container_width=True
        )

    cap.release()