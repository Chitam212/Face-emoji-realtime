import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# ======================
# LOAD MODEL
# ======================
model = load_model("Emotion_little_vgg_final.h5")

# ======================
# LOAD FACE DETECTOR
# ======================
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ======================
# CLASS LABELS (FER2013)
# ⚠️ ĐẢM BẢO ĐÚNG THỨ TỰ KHI TRAIN
# ======================
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

# ======================
# WEBCAM
# ======================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Không mở được webcam")
    exit()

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
        # Vẽ bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (0, 255, 0), 2)

        # ROI
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float") / 255.0

        roi = img_to_array(roi_gray)
        roi = np.expand_dims(roi, axis=0)

        # Predict
        preds = model.predict(roi, verbose=0)[0]
        emotion = emotion_labels[np.argmax(preds)]
        confidence = np.max(preds)

        label = f"{emotion} ({confidence*100:.1f}%)"

        # Hiển thị
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition - VGG", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
