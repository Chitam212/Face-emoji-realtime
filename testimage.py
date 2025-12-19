import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
# LOAD MODEL
model = load_model("Emotion_MobileNetV2_finetune.h5")

# LABELS
emotion_labels = [
    'Angry', 'Disgust', 'Fear',
    'Happy', 'Sad', 'Surprise', 'Neutral'
]

# ĐỌC ẢNH
img = cv2.imread("hinh-anh-nu-cuoi-dep-1.jpg")
# BGR → RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# RESIZE ĐÚNG INPUT
img = cv2.resize(img, (96, 96))
# CHUẨN HÓA
img = preprocess_input(img)
# RESHAPE
img = np.expand_dims(img, axis=0)
# PREDICT
pred = model.predict(img)
emotion = emotion_labels[np.argmax(pred)]
print("Cảm xúc dự đoán:", emotion)
print("Xác suất:", pred)
