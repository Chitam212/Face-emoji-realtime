from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.metrics import Precision

#
# CẤU HÌNH (VGG)
#
img_size = 48
batch_size = 32

validation_data_dir = 'D:/PYTHON/Model/validation'

#
# DATA GENERATOR (GRAY)
#
val_datagen = ImageDataGenerator(rescale=1./255)

validation_generator = val_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(img_size, img_size),
    color_mode='grayscale',   # 🔴 QUAN TRỌNG
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

#
# LOAD MODEL VGG
#
model = load_model(
    "Emotion_little_vgg_final.h5",
    custom_objects={"Precision": Precision}
)

# COMPILE LẠI (AN TOÀN)
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy', Precision(name='precision')]
)

# EVALUATE
loss, acc, pre = model.evaluate(validation_generator, verbose=1)

# LƯU KẾT QUẢ
with open("Cnnacc&pre.txt", "w", encoding="utf-8") as f:
    f.write("=== Emotion Little VGG Evaluation ===\n\n")
    f.write(f"Validation Loss      : {loss:.4f}\n")
    f.write(f"Validation Accuracy  : {acc:.4f}\n")
    f.write(f"Validation Precision : {pre:.4f}\n")

print(" save")
