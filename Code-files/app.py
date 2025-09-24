from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, validator
from typing import Dict, Optional
import logging
import datetime
from src.model_utils import auto_load_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SvaraAI - Reply Classifier",
    description="Classify email replies as positive / neutral / negative",
    version="1.0.0",
    docs_url="/docs",  # Customize docs path
    redoc_url="/redoc"
)

class PredictRequest(BaseModel):
    text: str
    
    @validator('text')
    def validate_text_length(cls, v):
        v = v.strip()
        if len(v) == 0:
            raise ValueError('Text cannot be empty or whitespace only')
        if len(v) > 10000:  # Prevent excessively long inputs
            raise ValueError('Text too long (max 10000 characters)')
        return v

class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_type: str

class HealthResponse(BaseModel):
    status: str
    model_type: Optional[str]
    timestamp: str

@app.on_event("startup")
async def load_model():
    """Load model during application startup."""
    try:
        model_type, model = auto_load_model("models")
        app.state.model = model
        app.state.model_type = model_type
        app.state.model_loaded_time = datetime.datetime.utcnow()
        logger.info(f"✅ Successfully loaded {model_type} model")
        
        # Test model with a sample prediction
        try:
            test_result = model.predict("This is a test")
            logger.info(f"✅ Model test prediction: {test_result['label']}")
        except Exception as e:
            logger.warning(f"⚠️ Model test prediction failed: {e}")
            
    except Exception as e:
        logger.error(f"❌ Model load failed: {e}")
        app.state.model = None
        app.state.model_type = None

@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirects to docs."""
    return {"message": "SvaraAI Reply Classifier API - See /docs for API documentation"}

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for monitoring."""
    status = "healthy" if app.state.model is not None else "unhealthy"
    
    return HealthResponse(
        status=status,
        model_type=getattr(app.state, 'model_type', None),
        timestamp=datetime.datetime.utcnow().isoformat()
    )

@app.get("/model-info")
async def model_info():
    """Get information about the loaded model."""
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_type": app.state.model_type,
        "status": "loaded",
        "loaded_at": app.state.model_loaded_time.isoformat()
    }
    
    # Add model-specific information if available
    if hasattr(app.state.model, 'get_model_info'):
        try:
            model_info = app.state.model.get_model_info()
            info.update(model_info)
        except Exception as e:
            logger.warning(f"Could not get model info: {e}")
    
    return info

@app.post("/predict", response_model=PredictResponse)
async def predict(request: Request, req: PredictRequest):
    """
    Classify text sentiment.
    
    - **text**: Input text to classify (1-10000 characters)
    - **returns**: Prediction with confidence scores
    """
    if app.state.model is None:
        raise HTTPException(
            status_code=503, 
            detail="Service unavailable: Model not loaded. Please try again later."
        )
    
    try:
        # Make prediction
        result = app.state.model.predict(req.text)
        
        # Build probabilities dictionary with proper labels
        probabilities = {}
        if "probabilities" in result:
            probabilities = result["probabilities"]
        elif "probs" in result:
            # Fallback to original probs array with inferred labels
            if hasattr(app.state.model, 'labels'):
                labels = app.state.model.labels
            elif hasattr(app.state.model, 'label_encoder'):
                labels = list(app.state.model.label_encoder.classes_)
            else:
                labels = [f"class_{i}" for i in range(len(result["probs"]))]
            
            probabilities = {
                label: float(prob) 
                for label, prob in zip(labels, result["probs"])
            }
        
        logger.info(f"Prediction: '{req.text[:50]}...' -> {result['label']} ({result['confidence']:.3f})")
        
        return PredictResponse(
            label=result["label"],
            confidence=float(result["confidence"]),
            probabilities=probabilities,
            model_type=app.state.model_type
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=500, 
            detail="Internal server error during prediction"
        )

@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: Exception):
    """Handle internal server errors gracefully."""
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

# Add CORS middleware if needed
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)