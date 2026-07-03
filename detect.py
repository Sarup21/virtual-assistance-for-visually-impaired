from ultralytics import YOLO
import cv2
import pyttsx3
import threading
import time

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Text to Speech
engine = pyttsx3.init()
engine.setProperty("rate", 160)

# Open Webcam
url="https://192.168.0.110:8080/video"
cap = cv2.VideoCapture(0 )

spoken = {}
DELAY = 4


def speak(text):
    engine.say(text)
    engine.runAndWait()


while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    results = model(frame)

    annotated = results[0].plot()

    current = time.time()

    for box in results[0].boxes:

        cls = int(box.cls[0])
        name = model.names[cls]

        x1, y1, x2, y2 = box.xyxy[0]

        center_x = (x1 + x2) / 2

        if center_x < w / 3:
            position = "on your left"

        elif center_x < 2 * w / 3:
            position = "in front of you"

        else:
            position = "on your right"

        message = f"{name} {position}"

        cv2.putText(
            annotated,
            message,
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        if message not in spoken or current - spoken[message] > DELAY:

            spoken[message] = current

            print(message)

            threading.Thread(
                target=speak,
                args=(message,),
                daemon=True
            ).start()

    cv2.imshow("Virtual Assistant", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()