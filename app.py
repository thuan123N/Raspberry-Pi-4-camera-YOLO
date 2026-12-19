import os
import time

import cv2
from flask import Flask, Response, jsonify, render_template
from ultralytics import YOLO

app = Flask(__name__)
camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
model_path = os.getenv("YOLO_MODEL_PATH", "/home/pi/usb-camera-web/yolo11n_ncnn_model")
model = YOLO(model_path, task="detect")
state = {"camera_ready": camera.isOpened(), "model": "YOLO11n NCNN", "fps": 0.0, "detections": []}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    state["camera_ready"] = camera.isOpened()
    return jsonify(state)


def generate_frames():
    frame_count = 0
    fps_started = time.monotonic()

    while True:
        success, frame = camera.read()
        if not success:
            time.sleep(0.1)
            continue

        frame = cv2.flip(frame, 1)
        results = model.predict(frame, imgsz=320, conf=0.25, verbose=False)
        result = results[0]
        frame = result.plot()
        state["detections"] = [
            {
                "name": model.names[int(box.cls[0].item())],
                "confidence": round(float(box.conf[0].item()), 2),
            }
            for box in result.boxes
        ]
        frame_count += 1
        elapsed = time.monotonic() - fps_started
        if elapsed >= 1:
            state["fps"] = round(frame_count / elapsed, 1)
            frame_count = 0
            fps_started = time.monotonic()

        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"


@app.route("/stream")
def stream():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host=os.getenv("CAMERA_WEB_HOST", "127.0.0.1"), port=5050, threaded=True)