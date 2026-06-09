"""
train.py
--------
Train a CNN (MobileNetV2 transfer learning) to classify medicinal plants.
Saves model to: model/plant_model.h5
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Config ───────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'plant_model.h5')
IMG_SIZE   = 128
EPOCHS     = 25
BATCH_SIZE = 32
# ─────────────────────────────────────────────────────────────────────────────


def build_model(num_classes):
    # MobileNetV2 pretrained on ImageNet — good for plant images
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = False  # freeze base layers

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['accuracy'],     label='Train')
    ax1.plot(history.history['val_accuracy'], label='Val')
    ax1.set_title('Accuracy'); ax1.legend()
    ax2.plot(history.history['loss'],     label='Train')
    ax2.plot(history.history['val_loss'], label='Val')
    ax2.set_title('Loss'); ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(DATA_DIR, 'training_history.png'))
    print("Plot saved to data/training_history.png")
    plt.show()


def train():
    X_train     = np.load(os.path.join(DATA_DIR, 'X_train.npy'))
    X_test      = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_train     = np.load(os.path.join(DATA_DIR, 'y_train.npy'))
    y_test      = np.load(os.path.join(DATA_DIR, 'y_test.npy'))
    class_names = np.load(os.path.join(DATA_DIR, 'class_names.npy'))

    num_classes  = len(class_names)
    y_train_cat  = to_categorical(y_train, num_classes)
    y_test_cat   = to_categorical(y_test,  num_classes)

    model = build_model(num_classes)
    model.summary()

    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2]
    )

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True,
                        monitor='val_accuracy', verbose=1),
        EarlyStopping(patience=6, restore_best_weights=True,
                      monitor='val_accuracy')
    ]

    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=BATCH_SIZE),
        validation_data=(X_test, y_test_cat),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    print(f"\nModel saved to {MODEL_PATH}")
    plot_history(history)


if __name__ == '__main__':
    train()
