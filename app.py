import os
import time
import uuid
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

import db


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "runs" / "detect" / "train-2" / "weights" / "best.pt"
RUN_DIR = MODEL_PATH.parent.parent
IMG_DIR = PROJECT_ROOT / "saved_images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


st.set_page_config(page_title="Kitchen Object Detection", layout="wide")
st.title("Kitchen Object Detection")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
    db.client.server_info()
except Exception as exc:
    st.error(f"Cannot start the application: {exc}")
    st.stop()


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Detect", "History", "Statistics", "Model results", "Live camera"]
)

# ---------------- TAB 1: DETECT ----------------
with tab1:
    conf = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)

    if source == "Upload":
        file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a picture")

    if file is not None:
        image = Image.open(file).convert("RGB")
        result = model.predict(image, conf=conf, verbose=False)[0]
        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        col1.image(image, caption="Original", use_container_width=True)
        col2.image(annotated_rgb, caption="Detections", use_container_width=True)

        objects = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            objects.append({
                "class_name": model.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": {
                    "x1": round(x1),
                    "y1": round(y1),
                    "x2": round(x2),
                    "y2": round(y2),
                },
            })

        if objects:
            st.dataframe(
                pd.DataFrame([
                    {"class": obj["class_name"], "confidence": obj["confidence"]}
                    for obj in objects
                ]),
                use_container_width=True,
            )
        else:
            st.info("No objects detected. Try lowering the confidence threshold.")

        if st.button("Save to MongoDB"):
            name = f"{uuid.uuid4().hex}.jpg"
            cv2.imwrite(str(IMG_DIR / name), annotated_bgr)
            db.save_detection(source.lower(), name, objects, conf)
            st.success("Saved to the database.")

# ---------------- TAB 2: HISTORY ----------------
with tab2:
    st.subheader("Saved detections")
    c1, c2 = st.columns(2)
    chosen = c1.multiselect("Filter by class", list(model.names.values()))
    min_conf = c2.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)

    docs = db.get_history(chosen, min_conf)
    st.write(f"{len(docs)} record(s)")

    for detection in docs:
        timestamp = detection["timestamp"]
        label = f"{timestamp:%Y-%m-%d %H:%M:%S}  |  {detection['count']} object(s)"
        with st.expander(label):
            img_path = IMG_DIR / detection["image_file"]
            if img_path.exists():
                st.image(str(img_path), width=400)
            st.dataframe(
                pd.DataFrame([
                    {"class": obj["class_name"], "confidence": obj["confidence"]}
                    for obj in detection["objects"]
                ]),
                use_container_width=True,
            )
            if st.button("Delete", key=str(detection["_id"])):
                db.delete_detection(detection["_id"])
                if img_path.exists():
                    os.remove(img_path)
                st.rerun()

# ---------------- TAB 3: STATISTICS ----------------
with tab3:
    stats = db.class_stats()
    if not stats:
        st.info("No data yet. Save some detections first.")
    else:
        df = pd.DataFrame(stats).rename(columns={"_id": "class"})
        df["avg_confidence"] = df["avg_confidence"].round(3)
        c1, c2 = st.columns(2)
        c1.subheader("Detections per class")
        c1.bar_chart(df.set_index("class")["total"])
        c2.subheader("Average confidence per class")
        c2.bar_chart(df.set_index("class")["avg_confidence"])
        st.dataframe(df, use_container_width=True)

        daily = pd.DataFrame(db.detections_per_day()).rename(columns={"_id": "date"})
        st.subheader("Activity per day")
        st.line_chart(daily.set_index("date")[["images", "objects"]])

# ---------------- TAB 4: MODEL RESULTS ----------------
with tab4:
    st.subheader(f"Training results ({RUN_DIR.name})")
    files = [
        "results.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "labels.jpg",
    ]
    for file_name in files:
        path = RUN_DIR / file_name
        if path.exists():
            st.image(str(path), caption=file_name, use_container_width=True)

# ---------------- TAB 5: LIVE CAMERA ----------------
with tab5:
    st.subheader("Live detection")
    c1, c2, c3 = st.columns(3)
    live_conf = c1.slider("Confidence", 0.1, 0.9, 0.4, 0.05, key="live_conf")
    cam_index = c2.number_input("Camera index", 0, 5, 0)
    save_every = c3.slider("Save to MongoDB every (seconds)", 1, 30, 5)
    auto_save = st.checkbox("Save detections automatically to MongoDB", value=True)

    run = st.checkbox("Start camera")
    frame_box = st.empty()
    info_box = st.empty()

    if run:
        cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            st.error("Cannot open the camera. Try another index, or close other apps using it.")
        else:
            last_save = 0
            prev_time = time.time()
            saved_count = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        st.warning("Camera stopped sending frames.")
                        break

                    result = model.predict(frame, conf=live_conf, device=0, verbose=False)[0]
                    annotated = result.plot()

                    now = time.time()
                    fps = 1 / max(now - prev_time, 1e-6)
                    prev_time = now

                    if auto_save and len(result.boxes) > 0 and now - last_save >= save_every:
                        objects = []
                        for box in result.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            objects.append({
                                "class_name": model.names[int(box.cls[0])],
                                "confidence": round(float(box.conf[0]), 3),
                                "bbox": {
                                    "x1": round(x1),
                                    "y1": round(y1),
                                    "x2": round(x2),
                                    "y2": round(y2),
                                },
                            })
                        name = f"{uuid.uuid4().hex}.jpg"
                        cv2.imwrite(str(IMG_DIR / name), annotated)
                        db.save_detection("live", name, objects, live_conf)
                        last_save = now
                        saved_count += 1

                    frame_box.image(annotated, channels="BGR", use_container_width=True)
                    names = ", ".join(sorted({
                        model.names[int(box.cls[0])] for box in result.boxes
                    })) or "nothing"
                    info_box.write(
                        f"FPS: {fps:.1f} | Seen: {names} | "
                        f"Saved this session: {saved_count}"
                    )
            finally:
                cap.release()
