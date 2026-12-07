# YOLOv8 Object Detection Using Laptop Camera

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## Student Task

* Capture your own image using the laptop camera.
* Detect the objects present in the image.
* Display the final output.
* Perform the experiment with **3 different scenes**.

## CODE
```
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import requests
os.makedirs("models", exist_ok=True)

files = {
    "yolov4.cfg":
    "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg",

    "yolov4.weights":
    "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4.weights",

    "coco.names":
    "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"
}

for name, url in files.items():
    path = os.path.join("models", name)

    if not os.path.exists(path):
        print("Downloading", name)

        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()

            with open(path + ".part", "wb") as f:
                for chunk in response.iter_content(8192):
                    f.write(chunk)

        os.replace(path + ".part", path)

    print(name, "Ready")

print("All files downloaded successfully")

net = cv2.dnn.readNetFromDarknet(
    "models/yolov4.cfg",
    "models/yolov4.weights"
)

net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

with open("models/coco.names", "r") as f:
    classes = f.read().strip().split("\n")

model = cv2.dnn_DetectionModel(net)

model.setInputParams(
    size=(320, 320),
    scale=1/255.0,
    swapRB=True
)

print("Model Loaded Successfully")
print("Total Classes:", len(classes))

cap = cv2.VideoCapture(0)

ret, frame = cap.read()
cap.release()

if ret:
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    plt.title("Webcam Test")
    plt.axis("off")
    plt.show()
else:
    print("Webcam not detected")
cap = cv2.VideoCapture(0)

os.makedirs("outputs", exist_ok=True)

if not cap.isOpened():
    raise RuntimeError("Webcam not available")

duration = 10
start_time = time.monotonic()
last_frame = None

try:
    while time.monotonic() - start_time < duration:

        ret, frame = cap.read()

        if not ret:
            break

        start = time.monotonic()

        # Detect objects
        ids, scores, boxes = model.detect(
            frame,
            confThreshold=0.5,
            nmsThreshold=0.4
        )

        # Draw bounding boxes
        for class_id, score, box in zip(ids, scores, boxes):

            x, y, w, h = box

            label = f"{classes[int(class_id)]} {float(score)*100:.1f}%"

            cv2.rectangle(
                frame, (x, y), (x+w, y+h),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, label,
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

        # Calculate FPS
        fps = 1 / max(time.monotonic() - start, 0.000001)

        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255), 2
        )

        # Display remaining time
        remaining = max(0, duration - (time.monotonic() - start_time))

        cv2.putText(
            frame, f"Time Left: {remaining:.1f}s",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

        last_frame = frame.copy()

        # Display webcam
        cv2.imshow("YOLOv4 Object Detection", frame)

        key = cv2.waitKey(1) & 0xFF

        # Manually save output
        if key == ord('s'):
            cv2.imwrite("outputs/detection_output.jpg", frame)
            print("Image Saved")

        # Stop early by pressing Q
        if key == ord('q'):
            break

finally:

    # Automatically save final frame
    if last_frame is not None:
        cv2.imwrite("outputs/detection_output.jpg", last_frame)
        print("Detection Image Saved Successfully")

    cap.release()
    cv2.destroyAllWindows()

    print("Object Detection Completed")
    print("Webcam Released")
from IPython.display import Image, display

display(Image(filename="outputs/detection_output.jpg"))
```

## OUTPUT

<img width="512" height="410" alt="download" src="https://github.com/user-attachments/assets/e2261e9a-54f1-4c1f-b978-7b652a0ebff2" />

<img width="640" height="480" alt="download" src="https://github.com/user-attachments/assets/1c718473-4146-48fd-a999-920df02c1604" />

## RESULT

Implementation of YOLOv8 Object Detection Using Laptop Camera is successfully executed.

