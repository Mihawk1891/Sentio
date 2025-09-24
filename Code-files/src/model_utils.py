"""
Model loading & inference utilities used by the API.
Supports both baseline (joblib) and transformer HF model.
"""
import os
import json
import numpy as np
import joblib
from typing import Dict, Any, Tuple, List, Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
from src.preprocess import heavy_clean, light_clean

class BaselineModelWrapper:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        try:
            obj = joblib.load(path)
        except Exception as e:
            raise ValueError(f"Error loading model from {path}: {e}")
        
        # Validate model structure
        required_keys = ["pipeline", "label_encoder"]
        missing_keys = [key for key in required_keys if key not in obj]
        if missing_keys:
            raise ValueError(f"Invalid model format. Missing keys: {missing_keys}")
        
        self.pipeline = obj["pipeline"]
        self.label_encoder = obj["label_encoder"]
        self.model_type = "baseline"
        
        # Store metadata if available
        self.metadata = obj.get("metadata", {})
        
        print(f"✅ Loaded baseline model with {len(self.label_encoder.classes_)} classes")

    def predict(self, text: str) -> Dict[str, Any]:
        """Predict sentiment for a single text."""
        if not text or not isinstance(text, str):
            return {"label": "unknown", "confidence": 0.0, "probs": []}
            
        cleaned = heavy_clean(text)
        if not cleaned.strip():  # Handle empty text after cleaning
            return {"label": "unknown", "confidence": 0.0, "probs": []}
            
        try:
            probs = self.pipeline.predict_proba([cleaned])[0]
            idx = int(np.argmax(probs))
            label = self.label_encoder.inverse_transform([idx])[0]
            confidence = float(probs[idx])
            
            # Create probability dictionary per class
            prob_dict = {
                cls: float(prob) 
                for cls, prob in zip(self.label_encoder.classes_, probs)
            }
            
            return {
                "label": label, 
                "confidence": confidence, 
                "probs": probs.tolist(),
                "probabilities": prob_dict
            }
        except Exception as e:
            print(f"Prediction error: {e}")
            return {"label": "error", "confidence": 0.0, "probs": []}

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Batch prediction for better efficiency."""
        if not texts:
            return []
            
        cleaned_texts = [heavy_clean(text) for text in texts]
        try:
            probs_array = self.pipeline.predict_proba(cleaned_texts)
            results = []
            for probs in probs_array:
                idx = int(np.argmax(probs))
                label = self.label_encoder.inverse_transform([idx])[0]
                confidence = float(probs[idx])
                results.append({
                    "label": label, 
                    "confidence": confidence, 
                    "probs": probs.tolist()
                })
            return results
        except Exception as e:
            print(f"Batch prediction error: {e}")
            return [{"label": "error", "confidence": 0.0, "probs": []} for _ in texts]

    def get_model_info(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "model_type": self.model_type,
            "classes": self.label_encoder.classes_.tolist(),
            "num_classes": len(self.label_encoder.classes_),
            **self.metadata
        }

class TransformerModelWrapper:
    def __init__(self, model_dir: str, device: str = None):
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
            
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = "transformer"
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            # Load label map
            label_map_path = os.path.join(model_dir, "label_map.json")
            if os.path.exists(label_map_path):
                with open(label_map_path, "r", encoding="utf-8") as f:
                    label_data = json.load(f)
                    self.labels = label_data.get("labels", [])
            else:
                # Try to infer from model config
                self.labels = [str(i) for i in range(self.model.config.num_labels)]
                
            print(f"✅ Loaded transformer model on {self.device} with {len(self.labels)} classes")
            
        except Exception as e:
            raise ValueError(f"Error loading transformer model from {model_dir}: {e}")

    def predict(self, text: str, max_length: int = 128) -> Dict[str, Any]:
        """Predict sentiment for a single text."""
        if not text or not isinstance(text, str):
            return {"label": "unknown", "confidence": 0.0, "probs": []}
            
        cleaned = light_clean(text)
        if not cleaned.strip():
            return {"label": "unknown", "confidence": 0.0, "probs": []}
            
        try:
            encoded = self.tokenizer(
                cleaned, 
                return_tensors="pt", 
                truncation=True, 
                max_length=max_length,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**encoded)
                logits = outputs.logits
                probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
                
            idx = int(np.argmax(probs))
            label = self.labels[idx] if idx < len(self.labels) else "unknown"
            confidence = float(probs[idx])
            
            # Create probability dictionary per class
            prob_dict = {
                cls: float(prob) 
                for cls, prob in zip(self.labels, probs)
            }
            
            return {
                "label": label, 
                "confidence": confidence, 
                "probs": probs.tolist(),
                "probabilities": prob_dict
            }
        except Exception as e:
            print(f"Transformer prediction error: {e}")
            return {"label": "error", "confidence": 0.0, "probs": []}

    def get_model_info(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "model_type": self.model_type,
            "device": self.device,
            "classes": self.labels,
            "num_classes": len(self.labels),
            "max_length": self.tokenizer.model_max_length
        }

def auto_load_model(models_dir: str = "models") -> Tuple[str, object]:
    """
    Automatically load the best available model.
    
    Priority: transformer > baseline
    
    Returns:
        Tuple of (model_type, model_wrapper)
    """
    transformer_dir = os.path.join(models_dir, "transformer")
    baseline_path = os.path.join(models_dir, "baseline_pipeline.joblib")
    
    # Check transformer model first
    transformer_model_path = os.path.join(transformer_dir, "pytorch_model.bin")
    if os.path.exists(transformer_model_path):
        print("🚀 Loading transformer model...")
        return ("transformer", TransformerModelWrapper(transformer_dir))
    
    # Fall back to baseline
    elif os.path.exists(baseline_path):
        print("📊 Loading baseline model...")
        return ("baseline", BaselineModelWrapper(baseline_path))
    
    else:
        available_models = []
        if os.path.exists(models_dir):
            available_models = os.listdir(models_dir)
        raise FileNotFoundError(
            f"No model found in {models_dir}. "
            f"Available files: {available_models}. "
            "Train a model first using train_baseline.py or train_transformer.py"
        )

# Utility function for quick testing
def test_model_prediction(model_wrapper, test_text: str = "I love this product!"):
    """Test the model with a sample text."""
    result = model_wrapper.predict(test_text)
    print(f"Text: '{test_text}'")
    print(f"Prediction: {result}")
    return result