from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import Precision
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# CẤU HÌNH
img_size = 96
batch_size = 32
num_classes = 7

validation_data_dir = 'D:/PYTHON/Model/validation'

# DATA
val_datagen = ImageDataGenerator(rescale=1./255)

validation_generator = val_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(img_size, img_size),
    color_mode='rgb',
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# LOAD MODEL FINE-TUNE
model = load_model(
    "Emotion_MobileNetV2_finetune.h5",
    custom_objects={"Precision": Precision}
)

# EVALUATE
loss, acc, pre = model.evaluate(validation_generator)

# LƯU KẾT QUẢ
with open("final_resultMobileV2.txt", "w", encoding="utf-8") as f:
    f.write("=== MobileNetV2 Fine-tune Result ===\n\n")
    f.write(f"Validation Loss     : {loss:.4f}\n")
    f.write(f"Validation Accuracy : {acc:.4f}\n")
    f.write(f"Validation Precision: {pre:.4f}\n")

print("  final_result.txt")
