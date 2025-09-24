from typing import Tuple, Dict, Optional
import pandas as pd
import os

def normalize_labels(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """Normalize sentiment labels to standard forms."""
    mapping = {
        "positive": "positive", "pos": "positive", "1": "positive",
        "negative": "negative", "neg": "negative", "0": "negative", 
        "neutral": "neutral", "neu": "neutral", "2": "neutral",
    }
    
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()
    df[label_col] = df[label_col].map(lambda x: mapping.get(x, "unknown"))
    
    # Check for unknown labels
    unknown_labels = df[df[label_col] == "unknown"][label_col].unique()
    if len(unknown_labels) > 0:
        print(f"Warning: Unknown labels found: {unknown_labels}")
    
    return df

def load_csv_text_label(path: str, text_col: str = "reply", label_col: str = "label") -> pd.DataFrame:
    """Load and preprocess CSV data with text and labels."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found: {path}")
    
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")
    
    if text_col not in df.columns or label_col not in df.columns:
        available_cols = ", ".join(df.columns)
        raise ValueError(f"CSV must contain '{text_col}' and '{label_col}'. Available columns: {available_cols}")
    
    # Basic data cleaning
    df = df[[text_col, label_col]].dropna(subset=[text_col, label_col])
    df = df.rename(columns={text_col: "text", label_col: "label"})
    
    if len(df) == 0:
        raise ValueError("No valid data found after cleaning")
    
    df = normalize_labels(df)
    return df

def train_val_split(df: pd.DataFrame, val_frac: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into training and validation sets."""
    if val_frac <= 0 or val_frac >= 1:
        raise ValueError("val_frac must be between 0 and 1")
    
    if len(df) < 10:
        raise ValueError("Dataset too small for splitting")
    
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    val_size = int(len(df) * val_frac)
    val_df = df.iloc[:val_size]
    train_df = df.iloc[val_size:]
    
    print(f"Split: {len(train_df)} training, {len(val_df)} validation samples")
    return train_df, val_df

def save_csv(df: pd.DataFrame, path: str):
    """Save DataFrame to CSV with error handling."""
    try:
        df.to_csv(path, index=False)
        print(f"Data saved to {path}")
    except Exception as e:
        raise IOError(f"Error saving to {path}: {e}")

def load_data(path: str, val_frac: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Complete pipeline: load data and split into train/validation."""
    df = load_csv_text_label(path)
    return train_val_split(df, val_frac=val_frac, random_state=random_state)

def get_label_distribution(df: pd.DataFrame) -> Dict[str, int]:
    """Get distribution of labels in the dataset."""
    return df['label'].value_counts().to_dict()

def analyze_dataset(df: pd.DataFrame, name: str = "Dataset"):
    """Comprehensive dataset analysis."""
    print(f"\n{name} Analysis:")
    print(f"Total samples: {len(df)}")
    print("Label distribution:")
    for label, count in get_label_distribution(df).items():
        print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")
    print(f"Text length stats: {df['text'].str.len().describe()[['mean', 'min', 'max']].to_dict()}")

if __name__ == "__main__":
    # Example usage
    try:
        # Replace with your actual CSV path
        csv_path = "your_data.csv"
        
        # Load and split data
        train_df, val_df = load_data(csv_path, val_frac=0.2)
        
        # Analyze datasets
        analyze_dataset(train_df, "Training Set")
        analyze_dataset(val_df, "Validation Set")
        
        # Save splits (optional)
        save_csv(train_df, "train_data.csv")
        save_csv(val_df, "val_data.csv")
        
        # Show sample data
        print("\nSample training data:")
        print(train_df.head())
        
    except Exception as e:
        print(f"Error: {e}")