import json
import os
import warnings

import joblib
import numpy as np
import tensorflow as tf
from keras.applications import VGG16
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.layers import Dense, Dropout, Flatten
from keras.models import Model
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# --- Configuration ---
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 10
LEARNING_RATE = 1e-4
FINE_TUNE_LEARNING_RATE = 1e-5
DATA_DIR = "data/images"
OUTPUT_MODEL_PATH = "models/cnn_stroke_model.h5"
CLASS_INDICES_PATH = "models/cnn_class_indices.joblib"  # Critical for inference
TEMPERATURE_PATH = "models/cnn_temperature.json"
CALIBRATION_REPORT_PATH = "models/cnn_calibration.json"


def learn_temperature(probabilities: np.ndarray, labels: np.ndarray, lr=0.01, steps=500):
    """Learn a temperature parameter for probability calibration via gradient descent."""
    logits = np.log(np.clip(probabilities, 1e-8, 1.0))
    temp = tf.Variable(1.0, dtype=tf.float32)
    y_true = tf.constant(labels, dtype=tf.int32)
    optimizer = tf.keras.optimizers.Adam(lr)

    for _ in range(steps):
        with tf.GradientTape() as tape:
            scaled_logits = logits / temp
            loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    y_true, scaled_logits, from_logits=True
                )
            )
        grads = tape.gradient(loss, temp)
        optimizer.apply_gradients([(grads, temp)])

    return float(tf.maximum(temp, 1e-3).numpy())


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins=15):
    """Compute a simple Expected Calibration Error (ECE)."""
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    ece = 0.0
    bin_bounds = np.linspace(0.0, 1.0, n_bins + 1)
    for lower, upper in zip(bin_bounds[:-1], bin_bounds[1:]):
        mask = (confidences > lower) & (confidences <= upper)
        if not np.any(mask):
            continue
        bin_confidence = confidences[mask].mean()
        bin_accuracy = (predictions[mask] == labels[mask]).mean()
        ece += np.abs(bin_confidence - bin_accuracy) * mask.mean()
    return float(ece)


def build_and_train_model():
    """
    Builds and trains the advanced CNN model, saving both the model,
    class name mappings, and calibration metadata.
    """
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print(
            f"[ERROR] Image data directory not found or is empty at '{DATA_DIR}'.\n"
            "Please create the 'data/images' folder with subfolders for each class "
            "(Normal, Hemorrhagic, Ischemic) and add your images."
        )
        return

    print("--- Starting Advanced CNN Training Pipeline ---")

    # Setup data augmentation and generators
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        validation_split=0.2,
    )
    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )
    validation_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    # Save the class indices mapping for the backend
    print(f"Found class indices: {train_generator.class_indices}")
    joblib.dump(train_generator.class_indices, CLASS_INDICES_PATH)
    print(f"[SUCCESS] Class indices saved to '{CLASS_INDICES_PATH}'.")

    # Build the model using Transfer Learning
    base_model = VGG16(
        weights="imagenet", include_top=False, input_shape=IMAGE_SIZE + (3,)
    )
    base_model.trainable = False
    x = Flatten()(base_model.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    predictions = Dense(len(train_generator.class_indices), activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile and initial train
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(
            OUTPUT_MODEL_PATH, save_best_only=True, monitor="val_accuracy", mode="max"
        ),
        EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ]

    history = model.fit(
        train_generator,
        epochs=INITIAL_EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
    )

    # Fine-tuning phase
    base_model.trainable = True
    for layer in base_model.layers[:-4]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_generator,
        epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
        initial_epoch=history.epoch[-1],
        validation_data=validation_generator,
        callbacks=callbacks,
    )

    print(f"[SUCCESS] Best model saved to '{OUTPUT_MODEL_PATH}'.")

    # === Temperature scaling calibration ===
    print("[Calibration] Running temperature scaling on validation split...")
    val_probs = model.predict(validation_generator, verbose=0)
    val_labels = validation_generator.classes
    temperature = learn_temperature(val_probs, val_labels)
    print(f"[Calibration] Learned temperature: {temperature:.4f}")

    # Apply calibrated probabilities for metrics
    logits = np.log(np.clip(val_probs, 1e-8, 1.0))
    scaled_logits = logits / temperature
    exp = np.exp(scaled_logits - scaled_logits.max(axis=1, keepdims=True))
    calibrated_probs = exp / exp.sum(axis=1, keepdims=True)

    ece_before = expected_calibration_error(val_probs, val_labels)
    ece_after = expected_calibration_error(calibrated_probs, val_labels)

    os.makedirs(os.path.dirname(TEMPERATURE_PATH), exist_ok=True)
    with open(TEMPERATURE_PATH, "w", encoding="utf-8") as fp:
        json.dump({"temperature": temperature}, fp, indent=2)
    with open(CALIBRATION_REPORT_PATH, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "ece_before": ece_before,
                "ece_after": ece_after,
                "temperature": temperature,
            },
            fp,
            indent=2,
        )
    print(
        f"[Calibration] Temperature saved to '{TEMPERATURE_PATH}'. "
        f"ECE before: {ece_before:.4f}, after: {ece_after:.4f}"
    )
    print("--- Pipeline Finished ---")


if __name__ == "__main__":
    build_and_train_model()