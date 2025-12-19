import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.metrics import Precision

#
# CONFIG
#
IMG_SIZE = 96
MODEL_PATH = r"D:\PYTHON\Model\Emotion_MobileNetV2_finetune.h5"
FACE_CASCADE = r"D:\PYTHON\Model\haarcascade_frontalface_default.xml"

class_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Sad',
    'Surprise',
    'Neutral'
]

# =========================
# LOAD MODEL & FACE DETECTOR
# =========================
face_classifier = cv2.CascadeClassifier(FACE_CASCADE)

model = load_model(
    MODEL_PATH,
    custom_objects={"Precision": Precision}
)

# =========================
# WEBCAM
# =========================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        # Draw face box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # ROI (RGB)
        roi = frame[y:y + h, x:x + w]
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        roi = roi.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        # Prediction
        preds = model.predict(roi, verbose=0)[0]
        label = class_labels[np.argmax(preds)]
        confidence = np.max(preds)

        text = f"{label} ({confidence*100:.1f}%)"
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition - MobileNetV2", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
