

# Sentio 

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Transformers](https://img.shields.io/badge/Transformers-4.35.0-orange.svg)](https://huggingface.co/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95.2-blue.svg)](https://fastapi.tiangolo.com)

A state-of-the-art sentiment analysis system that classifies text into positive, negative, or neutral sentiments using both traditional ML and transformer-based approaches.

## 📋 Table of Contents

- [🎯 Project Overview](#-project-overview)
- [✨ Features](#-features)
- [🛠️ Installation](#️-installation)
- [🚀 Quick Start](#-quick-start)
- [📊 Model Performance](#-model-performance)
- [📁 Project Structure](#-project-structure)
- [🔌 API Documentation](#-api-documentation)
- [🧪 Testing](#-testing)
- [🐳 Docker Deployment](#-docker-deployment)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

## 🎯 Project Overview

This project implements a comprehensive sentiment analysis pipeline as part of the SvaraAI AI/ML Engineer Internship Assignment. The system includes:

- **Baseline Model**: TF-IDF + Logistic Regression (98.6% accuracy)
- **Transformer Model**: Fine-tuned DistilBERT for state-of-the-art performance
- **REST API**: FastAPI-based service for easy integration
- **Evaluation Framework**: Comprehensive metrics including accuracy, F1 scores

The system is designed to classify email replies from prospects into sentiment categories to help sales teams prioritize their efforts effectively.

## ✨ Features

### 🔧 Machine Learning Pipeline
- **Data Preprocessing**: Advanced text cleaning with spaCy lemmatization and stopword removal
- **Baseline Model**: Efficient TF-IDF vectorization with Logistic Regression
- **Transformer Model**: Fine-tuned DistilBERT using Hugging Face
- **Model Evaluation**: Accuracy, F1 macro, and F1 weighted metrics

### 🌐 API Service
- **FastAPI Backend**: High-performance async API
- **Automatic Model Selection**: Prioritizes transformer model when available
- **JSON Input/Output**: Easy integration with web applications
- **Error Handling**: Comprehensive error responses

### 📊 Performance Metrics
- **High Accuracy**: 98.6% accuracy on validation set
- **Balanced Performance**: Similar precision and recall across classes
- **Real-time Prediction**: Fast inference suitable for production

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (for transformer training)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/SvaraAI.git
   cd SvaraAI
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download spaCy model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

## 🚀 Quick Start

### Training Models

#### Train Baseline Model
```bash
python Code-files/run_train_baseline.py --data_path data/replies.csv --verbose
```

#### Train Transformer Model
```bash
python Code-files/run_simple_train_transformer.py --data_path data/replies.csv --verbose
```

### Running the API

1. **Start the API server**
   ```bash
   python api.py
   ```

2. **Make predictions**
   ```bash
   curl -X POST "http://localhost:8000/predict" \
        -H "Content-Type: application/json" \
        -d '{"text": "I love this product!"}'
   ```

   Example response:
   ```json
   {
     "label": "positive",
     "confidence": 0.98,
     "model_type": "transformer"
   }
   ```

### Interactive Testing

```bash
python predict_text.py
```

## 📊 Model Performance

| Model | Accuracy | F1 Macro | F1 Weighted | Training Time |
|-------|----------|-----------|-------------|---------------|
| Baseline (TF-IDF + LR) | 98.6% | 98.6% | 98.6% | ~30 seconds |
| Transformer (DistilBERT) | ~99%* | ~99%* | ~99%* | ~15 minutes |

*Estimated based on training loss and validation performance

### Performance Insights

- **Baseline Model**: Excellent performance with minimal computational resources
- **Transformer Model**: Slightly better performance, especially for complex sentences
- **Both Models**: Show balanced precision and recall across all sentiment classes

## 📁 Project Structure

```
SvaraAI/
├── Code-files/
│   ├── src/
│   │   ├── data_utils.py          # Data loading and preprocessing
│   │   ├── preprocess.py         # Text cleaning utilities
│   │   ├── model_utils.py        # Model loading and inference
│   │   ├── metrics_utils.py      # Evaluation metrics
│   │   ├── train_baseline.py     # Baseline model training
│   │   └── simple_train_transformer.py  # Transformer training
│   ├── run_train_baseline.py     # Baseline training script
│   └── run_simple_train_transformer.py  # Transformer training script
├── data/
│   └── replies.csv               # Dataset with labeled replies
├── models/
│   ├── baseline_pipeline.joblib   # Trained baseline model
│   └── simple_transformer/      # Trained transformer model
├── api.py                       # FastAPI application
├── compare_models.py            # Model comparison utility
├── predict_text.py              # Interactive prediction tool
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── answers.md                  # Assignment answers
```

## 🔌 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Predict Sentiment
- **URL**: `/predict`
- **Method**: `POST`
- **Description**: Predict sentiment of input text
- **Request Body**:
  ```json
  {
    "text": "Your text here"
  }
  ```
- **Response**:
  ```json
  {
    "label": "positive",
    "confidence": 0.98,
    "model_type": "transformer",
    "probabilities": {
      "positive": 0.98,
      "neutral": 0.015,
      "negative": 0.005
    }
  }
  ```

#### 2. Root Endpoint
- **URL**: `/`
- **Method**: `GET`
- **Description**: API information
- **Response**:
  ```json
  {
    "message": "Sentiment Analysis API",
    "model_type": "transformer"
  }
  ```

### Error Responses

- **400 Bad Request**: Invalid input format
- **500 Internal Server Error**: Model prediction error

## 🧪 Testing

### Unit Tests

```bash
# Test model loading
python -c "from model_utils import auto_load_model; print('Model loading test passed')"

# Test prediction
python -c "
from model_utils import auto_load_model
model_type, model = auto_load_model()
result = model.predict('I love this!')
print(f'Prediction: {result[\"label\"]}')
"
```

### Integration Tests

```bash
# Test API endpoint
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "Test message"}'

# Test both models
python compare_models.py
```

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t svaraa-sentiment-api .
```

### Run Container

```bash
docker run -p 8000:8000 svaraa-sentiment-api
```

### Docker Compose

```yaml
version: '3.8'

services:
  sentiment-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - PYTHONPATH=/app
    volumes:
      - ./models:/app/models
```

Run with:
```bash
docker-compose up
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit your changes** (`git commit -m 'Add amazing feature'`)
4. **Push to the branch** (`git push origin feature/amazing-feature`)
5. **Open a Pull Request**

### Development Guidelines

- Follow PEP 8 style guidelines
- Write meaningful commit messages
- Add tests for new features
- Update documentation as needed

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Hugging Face Transformers](https://huggingface.co/transformers) for the transformer model
- [scikit-learn](https://scikit-learn.org/) for the baseline model
- [spaCy](https://spacy.io/) for text preprocessing
- [FastAPI](https://fastapi.tiangolo.com/) for the API framework

## 📞 Contact

For questions or suggestions, please open an issue in the repository or contact [your.email@example.com](pranavbansode2604@gmail.com).

---

<div align="center">
  <p>Made with ❤️ for SvaraAI</p>
  <p>© 2023 SvaraAI. All rights reserved.</p>

</div>
