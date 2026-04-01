import os
import io
import numpy as np
import librosa
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

app = FastAPI(title="BioSonar Acoustic Classifier API")

# Load model
# The path is relative to the backend folder
MODEL_PATH = os.path.join(os.path.dirname(__file__), "data", "model", "biosonar_model.h5")

try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    else:
        print(f"Model not found at {MODEL_PATH}")
        model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

CLASS_NAMES = ['marine_life', 'ambient', 'ship', 'explosion']

def preprocess_audio(file_bytes):
    """
    Processes audio to Mel Spectrogram matching training specs.
    1. Load at 16kHz
    2. Trim/Pad to 5s
    3. Generate Mel Spectrogram (128 bins)
    4. Normalize (power_to_db and scale 0-1)
    5. Reshape for CNN (1, 128, time, 1)
    """
    try:
        # Load audio (16kHz)
        # librosa.load can take a file-like object
        audio, _ = librosa.load(io.BytesIO(file_bytes), sr=16000)
        
        # Trim or pad to 5 seconds (16000 * 5 = 80000 samples)
        target_length = 80000
        if len(audio) > target_length:
            audio = audio[:target_length]
        else:
            audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
            
        # Convert to Mel Spectrogram (128 bins)
        # Using default n_fft=2048, hop_length=512 as in train.py (implied by default)
        spec = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=128)
        spec_db = librosa.power_to_db(spec, ref=np.max)
        
        # Normalize (same as training: map to 0-1 range)
        # Based on: norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-6)
        min_val = spec_db.min()
        max_val = spec_db.max()
        norm = (spec_db - min_val) / (max_val - min_val + 1e-6)
        
        # Reshape to match model input (Batch, Height, Width, Channels)
        # Transpose or Keep based on Model definition? 
        # In train.py: prep = norm[np.newaxis, ..., np.newaxis]
        # This keeps (Batch, Freq, Time, 1)
        prep = norm[np.newaxis, ..., np.newaxis]
        return prep
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing audio: {str(e)}")

@app.get("/")
async def root():
    return {"message": "BioSonar API is running", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model:
        raise HTTPException(status_code=500, detail="Prediction model is not loaded on the server.")
    
    # Check file extension
    allowed_extensions = {".wav", ".mp3", ".flac", ".ogg"}
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{file_ext}'. Supported: {', '.join(allowed_extensions)}")
    
    try:
        # Read the file content
        content = await file.read()
        
        # Preprocess
        processed_input = preprocess_audio(content)
        
        # Prediction
        prediction = model.predict(processed_input, verbose=0)
        class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][class_idx])
        
        return {
            "prediction": CLASS_NAMES[class_idx],
            "confidence": round(confidence, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
