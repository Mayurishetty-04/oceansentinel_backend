import os
import librosa
import numpy as np

def load_audio_data(data_path, sample_rate=16000, duration=5, max_samples_per_class=25):
    """
    Loads audio files from subdirectories, converts to Mel Spectrograms.
    Assigns labels: marine_life=0, ambient=1, ship=2, explosion=3.
    Limits samples per class to ensure a balanced dataset.
    """
    labels_map = {'marine_life': 0, 'ambient': 1, 'ship': 2, 'explosion': 3}
    X, y = [], []
    target_samples = sample_rate * duration
    
    for label_name, label_id in labels_map.items():
        class_folder = os.path.join(data_path, label_name)
        if not os.path.exists(class_folder): continue
        
        print(f"Processing class: {label_name} (label {label_id})...")
        count = 0
        
        # Recursively find audio files
        for root, _, files in os.walk(class_folder):
            if count >= max_samples_per_class: break
            for file in files:
                if count >= max_samples_per_class: break
                if file.lower().endswith(('.wav', '.mp3', '.flac')):
                    file_path = os.path.join(root, file)
                    try:
                        audio, _ = librosa.load(file_path, sr=sample_rate)
                        audio = audio[:target_samples] if len(audio) > target_samples else np.pad(audio, (0, target_samples - len(audio)), 'constant')
                        
                        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=128)
                        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                        mel_spec_normalized = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
                        
                        X.append(mel_spec_normalized)
                        y.append(label_id)
                        count += 1
                    except Exception: continue
        
        print(f"  Loaded {count} samples for {label_name}.")
    
    X = np.array(X)
    y = np.array(y)
    if len(X) > 0: X = X[..., np.newaxis]
    return X, y
    
    X = np.array(X)
    y = np.array(y)
    
    # Add channel dimension for CNN (Height, Width, Channel)
    if len(X) > 0:
        X = X[..., np.newaxis]
        
    return X, y

if __name__ == "__main__":
    # Test loading
    DATA_PATH = os.path.join("..", "data", "raw")
    print(f"Testing loader with path: {os.path.abspath(DATA_PATH)}")
    X, y = load_audio_data(DATA_PATH)
    print(f"Loaded {len(X)} samples.")
    if len(X) > 0:
        print(f"Feature shape: {X.shape}")
        print(f"Labels counts: {np.unique(y, return_counts=True)}")
