import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import librosa
from dataset_loader import load_audio_data

# Configurations
DATA_PATH = os.path.join("..", "data", "raw")
MODEL_SAVE_PATH = os.path.join("..", "data", "model", "biosonar_model.h5")
BATCH_SIZE = 16
EPOCHS = 8
CLASS_NAMES = ['marine_life', 'ambient', 'ship', 'explosion']

def build_model(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(4, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def run_verification(model):
    """Verifies the model by predicting on one sample from each class."""
    print("\n" + "="*40)
    print("      FINAL BACKEND VERIFICATION")
    print("="*40)
    print(f"{'Target Class':<15} | {'Prediction':<15} | {'Confidence'}")
    print("-" * 50)
    
    for class_name in CLASS_NAMES:
        class_folder = os.path.join(DATA_PATH, class_name)
        file_path = None
        for r, _, files in os.walk(class_folder):
            for f in files:
                if f.lower().endswith(('.wav', '.mp3')):
                    file_path = os.path.join(r, f)
                    break
            if file_path: break
        
        if not file_path:
            print(f"{class_name:<15} | (No audio found)")
            continue
            
        # Preprocess
        audio, _ = librosa.load(file_path, sr=16000)
        target = 16000 * 5
        audio = audio[:target] if len(audio) > target else np.pad(audio, (0, target - len(audio)), 'constant')
        spec = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=128)
        spec_db = librosa.power_to_db(spec, ref=np.max)
        norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-6)
        prep = norm[np.newaxis, ..., np.newaxis]
        
        # Predict
        preds = model.predict(prep, verbose=0)
        idx = np.argmax(preds[0])
        conf = preds[0][idx]
        print(f"{class_name:<15} | {CLASS_NAMES[idx]:<15} | {conf:.2%}")
    print("="*40 + "\n")

def main():
    print("1. Loading Balanced Dataset...")
    X, y = load_audio_data(DATA_PATH, max_samples_per_class=25)
    
    if len(X) == 0:
        print("Error: No data loaded."); return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = build_model(X_train.shape[1:])
    
    print("\n2. Training Model...")
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test), verbose=1)

    print("\n3. Saving Model...")
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved: {MODEL_SAVE_PATH}")

    # Final Check
    run_verification(model)

if __name__ == "__main__":
    main()
