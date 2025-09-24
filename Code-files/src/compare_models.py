import sys
import os

# Add the Code-files directory to the path
sys.path.insert(0, 'D:\\SvaraAI\\Code-files')

from model_utils import auto_load_model

def main():
    print("Comparing trained models...")
    
    # Load the best available model
    model_type, model_wrapper = auto_load_model()
    print(f"Loaded model type: {model_type}")
    
    # Test with sample texts
    test_texts = [
        "I absolutely love this! It's amazing!",
        "This is the worst product I've ever bought.",
        "It's okay, nothing special but does the job.",
        "Not bad, could be better.",
        "Excellent quality and fast delivery!"
    ]
    
    print("\nPredictions:")
    print("-" * 50)
    for text in test_texts:
        result = model_wrapper.predict(text)
        print(f"Text: '{text}'")
        print(f"Prediction: {result['label']} (confidence: {result['confidence']:.2f})")
        print("-" * 50)

if __name__ == "__main__":
    main()