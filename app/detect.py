import cv2
import numpy as np
import os
import csv
import time
import winsound

from datetime import datetime
from tensorflow.keras.models import load_model



BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "mask_detector.h5"
)

print("Loading model from:")
print(MODEL_PATH)

model = load_model(MODEL_PATH)


face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


os.makedirs("violations", exist_ok=True)
os.makedirs("logs", exist_ok=True)


LOG_FILE = "logs/violations.csv"

if not os.path.exists(LOG_FILE):

    with open(
        LOG_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Timestamp",
            "Status"
        ])


def log_violation(status):

    with open(
        LOG_FILE,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            status
        ])




mask_count = 0
no_mask_count = 0

last_alert_time = 0



cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        try:

            face_crop = frame[
                y:y+h,
                x:x+w
            ]

            face = cv2.resize(
                face_crop,
                (128, 128)
            )

            face = face.astype(
                "float32"
            ) / 255.0

            face = np.expand_dims(
                face,
                axis=0
            )

            prediction = model.predict(
                face,
                verbose=0
            )[0][0]

            print(
                f"Prediction: {prediction:.6f}"
            )

        
            

            if prediction > 0.5:

                label = "No Mask"

                color = (
                    0,
                    0,
                    255
                )

                no_mask_count += 1

                current_time = time.time()

                if current_time - last_alert_time > 5:

                    winsound.Beep(
                        1000,
                        500
                    )

                    filename = os.path.join(
                        "violations",
                        f"violation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    )

                    cv2.imwrite(
                        filename,
                        frame
                    )

                    log_violation(
                        "No Mask"
                    )

                    last_alert_time = current_time

            else:

                label = "Mask"

                color = (
                    0,
                    255,
                    0
                )

                mask_count += 1


            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        except Exception as e:

            print(
                "Face Processing Error:",
                e
            )



    cv2.putText(
        frame,
        f"Mask Count: {mask_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"No Mask Count: {no_mask_count}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "Face Mask Detection System",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()

cv2.destroyAllWindows()