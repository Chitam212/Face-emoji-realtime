import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision

import os
#3 CẤU HÌNH
num_classes = 7
img_size = 96
batch_size = 32
epochs = 25
#DATA GENERATOR
train_data_dir = 'D:/PYTHON/Model/train'
validation_data_dir = 'D:/PYTHON/Model/validation'
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)
train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=(img_size, img_size),
    color_mode='rgb',
    batch_size=batch_size,
    class_mode='categorical'
)
validation_generator = val_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(img_size, img_size),
    color_mode='rgb',
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)
#4. LOAD MOBILENETV2

base_model = MobileNetV2(
    input_shape=(img_size, img_size, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False
#PHÂN LOẠI
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)
#COMPILE (GIAI ĐOẠN 1)
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
callbacks = [
    ModelCheckpoint('Emotion_MobileNetV2_stage1.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1),
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, verbose=1)
]

history_stage1 = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator,
    callbacks=callbacks
)
#Fine tune 30layer
for layer in base_model.layers[-30:]:
    layer.trainable = True
# comple
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=[
        'accuracy',
        Precision(name='precision')
    ]
)

#TRAIN FINETUNE
history_stage2 = model.fit(
    train_generator,
    epochs=25,
    validation_data=validation_generator,
    callbacks=[
        ModelCheckpoint('Emotion_MobileNetV2_finetune.h5',
                        monitor='val_accuracy',
                        save_best_only=True,
                        verbose=1),
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, verbose=1)
    ]
)

train_acc = history_stage2.history['accuracy'][-1]
val_acc   = history_stage2.history['val_accuracy'][-1]

train_pre = history_stage2.history['precision'][-1]
val_pre   = history_stage2.history['val_precision'][-1]

print("Train Accuracy:", train_acc)
print("Validation Accuracy:", val_acc)

print("Train Precision:", train_pre)
print("Validation Precision:", val_pre)
