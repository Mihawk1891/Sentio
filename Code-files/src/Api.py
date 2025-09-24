from fastapi import FastAPI
from pydantic import BaseModel
import sys
import os

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
# Add the src directory to Python path (src is in the same directory as this script)
src_dir = os.path.join(script_dir, 'src')
sys.path.insert(0, src_dir)

# Now import the modules
from model_utils import auto_load_model

app = FastAPI(title="Sentiment Analysis API")

# Load model
try:
    # Models directory is one level up from Code-files
    models_dir = os.path.join(script_dir, '..', 'models')
    model_type, model_wrapper = auto_load_model(models_dir)
    print(f"Loaded model type: {model_type}")
except Exception as e:
    print(f"Error loading model: {e}")
    model_type = "none"
    model_wrapper = None

class TextRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: str
    confidence: float
    model_type: str

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TextRequest):
    if model_wrapper is None:
        return {"label": "error", "confidence": 0.0, "model_type": "none"}
    
    result = model_wrapper.predict(request.text)
    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "model_type": model_type
    }

@app.get("/")
async def root():
    return {"message": "Sentiment Analysis API", "model_type": model_type}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)