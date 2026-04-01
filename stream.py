import os
import asyncio
import numpy as np
import librosa
import tensorflow as tf
import json
import io
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, File, UploadFile, HTTPException

# Optional: Suppress TF OneDNN warning if desired
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

app = FastAPI(title="BioSonar Real-Time Stream Simulation")

# Load model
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

ALERT_MAPPING = {
    "explosion": "BLAST ALERT",
    "ship": "VESSEL DETECTED",
    "marine_life": "NORMAL",
    "ambient": "NORMAL"
}

SEVERITY_MAPPING = {
    "explosion": "CRITICAL",
    "ship": "WARNING",
    "marine_life": "SAFE",
    "ambient": "NORMAL"
}

ZONES = [
    {"location": "Arabian Sea", "coordinates": "12.97°N, 77.59°E", "zone": "Protected Coral Zone"},
    {"location": "Bay of Bengal", "coordinates": "14.12°N, 85.12°E", "zone": "Commercial Shipping Lane"},
    {"location": "Indian Ocean", "coordinates": "0.55°S, 73.11°E", "zone": "Open Ocean"},
    {"location": "Andaman Sea", "coordinates": "10.45°N, 92.40°E", "zone": "Marine Sanctuary"}
]

def preprocess_audio_file(file_path):
    """
    Identical preprocessing to training and api.py
    """
    try:
        # Load audio (16kHz)
        audio, _ = librosa.load(file_path, sr=16000)
        
        # Trim or pad to 5 seconds (80000 samples)
        target_length = 80000
        if len(audio) > target_length:
            audio = audio[:target_length]
        else:
            audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
            
        # Convert to Mel Spectrogram (128 bins)
        spec = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=128)
        spec_db = librosa.power_to_db(spec, ref=np.max)
        
        # Normalize (0-1)
        min_val = spec_db.min()
        max_val = spec_db.max()
        norm = (spec_db - min_val) / (max_val - min_val + 1e-6)
        
        # Reshape for Batch dimension
        prep = norm[np.newaxis, ..., np.newaxis]
        return prep
    except Exception as e:
        print(f"Error preprocessing {file_path}: {e}")
        return None

def preprocess_audio_bytes(file_bytes):
    """
    Identical preprocessing for raw bytes uploaded via API
    """
    try:
        # Load audio from bytes (16kHz)
        audio, _ = librosa.load(io.BytesIO(file_bytes), sr=16000)
        
        # Trim or pad to 5 seconds (80000 samples)
        target_length = 80000
        if len(audio) > target_length:
            audio = audio[:target_length]
        else:
            audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
            
        # Convert to Mel Spectrogram (128 bins)
        spec = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=128)
        spec_db = librosa.power_to_db(spec, ref=np.max)
        
        # Normalize (0-1)
        min_val = spec_db.min()
        max_val = spec_db.max()
        norm = (spec_db - min_val) / (max_val - min_val + 1e-6)
        
        # Reshape for Batch dimension
        prep = norm[np.newaxis, ..., np.newaxis]
        return prep
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing audio data: {str(e)}")

def get_audio_files(data_dir):
    """
    Collects all audio sample files from the raw data directory
    """
    audio_files = []
    if not os.path.exists(data_dir):
        return []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
                audio_files.append(os.path.join(root, file))
    return audio_files

# Initialize samples list
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
AUDIO_SAMPLES = get_audio_files(DATA_DIR)

from fastapi.responses import HTMLResponse

@app.get("/")
async def root():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>BioSonar Live Monitor</title>
        <style>
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                background-color: #0d1117; 
                color: #c9d1d9; 
                display: flex; 
                flex-direction: column; 
                align-items: center; 
                justify-content: center; 
                height: 100vh; 
                margin: 0; 
            }
            .container { 
                background-color: #161b22; 
                border: 1px solid #30363d; 
                border-radius: 12px; 
                padding: 2.5rem; 
                width: 450px; 
                text-align: center; 
                box-shadow: 0 12px 48px rgba(0,0,0,0.6); 
            }
            h1 { 
                color: #58a6ff; 
                margin-top: 0;
                margin-bottom: 0.5rem; 
                font-size: 2rem;
            }
            .subtitle {
                color: #8b949e;
                margin-bottom: 2rem;
                font-size: 0.9rem;
            }
            .status-container {
                margin-bottom: 2rem;
                font-size: 0.9rem;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .status-indicator { 
                display: inline-block; 
                width: 10px; 
                height: 10px; 
                border-radius: 50%; 
                background-color: #8b949e; 
                margin-right: 12px; 
                box-shadow: 0 0 8px currentColor;
            }
            .prediction-box { 
                padding: 2rem; 
                border-radius: 12px; 
                background: #0d1117; 
                border: 1px solid #30363d; 
                margin-bottom: 1.5rem;
            }
            .class-name { 
                font-size: 2rem; 
                font-weight: 800; 
                text-transform: uppercase; 
                margin-bottom: 0.5rem;
                letter-spacing: 2px;
            }
            .confidence { 
                color: #8b949e; 
                font-size: 1rem;
                margin-bottom: 1rem;
            }
            .alert { 
                font-weight: 700; 
                padding: 0.75rem; 
                border-radius: 6px; 
                font-size: 1.1rem;
                text-transform: uppercase;
                transition: all 0.3s ease;
            }
            .alert-normal { 
                background-color: #23863615; 
                color: #3fb950; 
                border: 1px solid #23863633;
            }
            .alert-warning { 
                background-color: #d2992215; 
                color: #e3b341; 
                border: 1px solid #d2992255;
                animation: pulse 2s infinite; 
            }
            .alert-danger { 
                background-color: #da363315; 
                color: #f85149; 
                border: 1px solid #da363355; 
                animation: pulse 1s infinite; 
            }
            @keyframes pulse { 
                0% { transform: scale(1); opacity: 1; } 
                50% { transform: scale(1.02); opacity: 0.8; } 
                100% { transform: scale(1); opacity: 1; } 
            }
            .source { 
                font-size: 0.85rem; 
                color: #484f58; 
                font-family: monospace;
            }
            .divider {
                height: 1px;
                background: #30363d;
                margin: 1.5rem 0;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>BioSonar AI</h1>
            <div class="subtitle">Real-time Hydrophone Monitoring Simulation</div>
            
            <div class="status-container">
                <span class="status-indicator" id="status-dot"></span>
                <span id="status-text">Initializing connection...</span>
            </div>
            
            <div class="prediction-box">
                <div class="class-name" id="class-name">--</div>
                <div class="confidence" id="confidence">Waiting for data...</div>
                <div class="divider"></div>
                <div id="alert-box" class="alert alert-normal">STANDBY</div>
            </div>
            
            <div class="source" id="source">IDLE</div>
        </div>

        <script>
            const host = window.location.host;
            const ws = new WebSocket(`ws://${host}/ws`);
            const statusDot = document.getElementById('status-dot');
            const statusText = document.getElementById('status-text');
            const className = document.getElementById('class-name');
            const confidence = document.getElementById('confidence');
            const alertBox = document.getElementById('alert-box');
            const sourceText = document.getElementById('source');

            ws.onopen = () => {
                statusDot.style.backgroundColor = '#238636';
                statusDot.style.color = '#238636';
                statusText.innerText = 'Live Feed Active';
            };

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                if (data.error) {
                    statusText.innerText = 'Error: ' + data.error;
                    statusDot.style.backgroundColor = '#da3633';
                    statusDot.style.color = '#da3633';
                    return;
                }
                
                className.innerText = data.class.replace('_', ' ');
                confidence.innerText = `Confidence Score: ${(data.confidence * 100).toFixed(2)}%`;
                sourceText.innerText = `RAW DATA: ${data.source}`;
                alertBox.innerText = data.alert;
                
                // Update alert style
                alertBox.className = 'alert';
                if (data.class === 'explosion') {
                    alertBox.classList.add('alert-danger');
                    className.style.color = '#f85149';
                } else if (data.class === 'ship') {
                    alertBox.classList.add('alert-warning');
                    className.style.color = '#e3b341';
                } else {
                    alertBox.classList.add('alert-normal');
                    className.style.color = '#58a6ff';
                }
            };

            ws.onclose = () => {
                statusDot.style.backgroundColor = '#8b949e';
                statusDot.style.color = '#8b949e';
                statusText.innerText = 'Feed Disconnected';
            };

            ws.onerror = (error) => {
                statusDot.style.backgroundColor = '#da3633';
                statusDot.style.color = '#da3633';
                statusText.innerText = 'Connection Error';
            };
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/predict")
async def predict_point(file: UploadFile = File(...)):
    """
    Manual prediction endpoint for one-off classification
    """
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")
        
    allowed_extensions = {".wav", ".mp3", ".flac", ".ogg"}
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Use: {', '.join(allowed_extensions)}")

    try:
        # Read file bytes
        content = await file.read()
        
        # Preprocess
        processed_input = preprocess_audio_bytes(content)
        
        if processed_input is not None:
            # Predict
            prediction = model.predict(processed_input, verbose=0)
            class_idx = np.argmax(prediction[0])
            confidence = float(prediction[0][class_idx])
            predicted_class = CLASS_NAMES[class_idx]
            
            import random
            zone_info = random.choice(ZONES)
            
            return {
                "class": predicted_class,
                "confidence": round(confidence, 4),
                "alert": ALERT_MAPPING.get(predicted_class, "NORMAL"),
                "severity": SEVERITY_MAPPING.get(predicted_class, "NORMAL"),
                "location": zone_info["location"],
                "coordinates": zone_info["coordinates"],
                "zone": zone_info["zone"],
                "source": file.filename
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Incoming stream connection...")
    
    if not model:
        await websocket.send_json({"error": "Model not loaded on server."})
        await websocket.close()
        return

    if not AUDIO_SAMPLES:
        await websocket.send_json({"error": "No audio samples found in data/raw/ directory."})
        await websocket.close()
        return

    try:
        sample_idx = 0
        while True:
            file_path = AUDIO_SAMPLES[sample_idx]
            
            # Predict and send result
            processed_input = preprocess_audio_file(file_path)
            
            if processed_input is not None:
                prediction = model.predict(processed_input, verbose=0)
                class_idx = np.argmax(prediction[0])
                confidence = float(prediction[0][class_idx])
                predicted_class = CLASS_NAMES[class_idx]
                
                import random
                zone_info = random.choice(ZONES)
                
                result = {
                    "class": predicted_class,
                    "confidence": round(confidence, 4),
                    "alert": ALERT_MAPPING.get(predicted_class, "NORMAL"),
                    "severity": SEVERITY_MAPPING.get(predicted_class, "NORMAL"),
                    "location": zone_info["location"],
                    "coordinates": zone_info["coordinates"],
                    "zone": zone_info["zone"],
                    "source": os.path.basename(file_path)
                }
                
                await websocket.send_json(result)
            
            # Continue to next sample in a circular loop
            sample_idx = (sample_idx + 1) % len(AUDIO_SAMPLES)
            
            # Simulated 3-second window
            await asyncio.sleep(3)
            
    except WebSocketDisconnect:
        print("Stream client disconnected.")
    except Exception as e:
        print(f"Streaming error: {e}")
    finally:
        try:
            # Check if websocket is still open before closing
            await websocket.close()
        except:
            pass

if __name__ == "__main__":
    # Start on port 8001 to avoid conflict with main api
    uvicorn.run(app, host="127.0.0.1", port=8001)
