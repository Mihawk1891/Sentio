"""
Baseline pipeline: TF-IDF + Logistic Regression.
Saves a joblib pipeline for quick inference.
"""
import os
import joblib
import json
import datetime
import numpy as np  # Added import
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from src.data_utils import load_csv_text_label
from src.preprocess import heavy_clean
from src.metrics_utils import evaluate_preds

def train_and_save_baseline(
    data_path: str, 
    output_dir: str, 
    test_size: float = 0.2, 
    random_state: int = 42,
    ngram_range: tuple = (1, 2),
    max_features: int = 20000,
    max_iter: int = 200,
    C: float = 1.0
) -> str:
    """
    Train and save a TF-IDF + Logistic Regression baseline model.
    
    Args:
        data_path: Path to CSV file with text and label columns
        output_dir: Directory to save the trained model
        test_size: Proportion of data to use for validation
        random_state: Random seed for reproducibility
        ngram_range: Range of n-grams for TF-IDF
        max_features: Maximum number of features for TF-IDF
        max_iter: Maximum iterations for Logistic Regression
        C: Regularization strength for Logistic Regression
    
    Returns:
        Path to the saved model file
    """
    # Input validation
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if test_size <= 0 or test_size >= 1:
        raise ValueError("test_size must be between 0 and 1")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and preprocess data
    try:
        df = load_csv_text_label(data_path)
    except Exception as e:
        raise ValueError(f"Error loading data: {e}")
    
    if len(df) < 10:
        raise ValueError(f"Dataset too small ({len(df)} samples). Need at least 10 samples.")
    
    print(f"Loaded dataset with {len(df)} samples")
    
    # Process text cleaning in batches to avoid memory spikes
    print("Cleaning text data...")
    text_clean = []
    total = len(df)
    for i, text in enumerate(df["text"]):
        if i % 1000 == 0:
            print(f"Processed {i}/{total} texts...")
        text_clean.append(heavy_clean(text))
    df["text_clean"] = text_clean

    X = df["text_clean"].tolist()
    y = df["label"].tolist()

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    print(f"Classes: {list(le.classes_)}")
    
    # Convert numpy types to Python types for JSON serialization
    class_distribution = {}
    for cls in le.classes_:
        # Convert numpy int32 to Python int
        class_distribution[str(cls)] = int(le.transform([cls])[0])
    print("Class distribution:", class_distribution)

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")

    # Create pipeline
    pipe = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=ngram_range, max_features=max_features)),
            ("clf", LogisticRegression(max_iter=max_iter, C=C, class_weight="balanced", 
                                     solver="saga", random_state=random_state))
        ]
    )

    # Train model
    print("Training baseline pipeline...")
    pipe.fit(X_train, y_train)

    # Evaluate
    y_pred = pipe.predict(X_val)
    metrics = evaluate_preds(y_val, y_pred)
    
    print("\n=== Baseline Model Results ===")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"F1 Macro: {metrics['f1_macro']:.3f}")
    print(f"F1 Weighted: {metrics['f1_weighted']:.3f}")
    print("\nClassification Report:")
    print(metrics["report"])

    # Save model and metadata
    model_path = os.path.join(output_dir, "baseline_pipeline.joblib")
    
    # Create model bundle
    model_bundle = {
        "pipeline": pipe,
        "label_encoder": le,
        "metadata": {
            "model_type": "TF-IDF + LogisticRegression",
            "training_date": datetime.datetime.now().isoformat(),
            "data_size": int(len(df)),  # Convert to Python int
            "classes": [str(cls) for cls in le.classes_],  # Ensure strings
            "class_distribution": class_distribution,  # Already converted
            "parameters": {
                "ngram_range": ngram_range,
                "max_features": int(max_features),  # Convert to Python int
                "test_size": float(test_size),  # Already Python float
                "random_state": int(random_state),  # Convert to Python int
                "max_iter": int(max_iter),  # Convert to Python int
                "C": float(C)  # Already Python float
            },
            "performance": {
                "accuracy": float(metrics["accuracy"]),
                "f1_macro": float(metrics["f1_macro"]),
                "f1_weighted": float(metrics["f1_weighted"])
            }
        }
    }
    
    joblib.dump(model_bundle, model_path)
    
    # Save metadata separately for easy inspection
    metadata_path = os.path.join(output_dir, "model_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(model_bundle["metadata"], f, indent=2)
    
    print(f"\nSaved baseline pipeline to {model_path}")
    print(f"Saved metadata to {metadata_path}")
    
    return model_path