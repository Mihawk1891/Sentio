#!/usr/bin/env python3
"""
Train baseline pipeline and save into models/.

Usage:
    python train_baseline_cli.py --data_path data/replies.csv
    python train_baseline_cli.py --data_path data/replies.csv --test_size 0.3 --verbose
"""
import argparse
import sys
import os
from src.train_baseline import train_and_save_baseline

def validate_args(args):
    """Validate command line arguments."""
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data file not found: {args.data_path}")
    
    if args.test_size <= 0 or args.test_size >= 1:
        raise ValueError("test_size must be between 0 and 1")
    
    if args.random_state < 0:
        raise ValueError("random_state must be non-negative")

def main():
    parser = argparse.ArgumentParser(
        description="Train a TF-IDF + Logistic Regression baseline model for reply classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--data_path", 
        required=True,
        help="Path to CSV file with text and label columns (default: 'reply', 'label')"
    )
    
    parser.add_argument(
        "--output_dir", 
        default="models",
        help="Directory to save trained pipeline and metadata"
    )
    
    parser.add_argument(
        "--test_size", 
        type=float, 
        default=0.2,
        help="Proportion of data to use for validation (0.0-1.0)"
    )
    
    parser.add_argument(
        "--random_state", 
        type=int, 
        default=42,
        help="Random seed for reproducibility"
    )
    
    parser.add_argument(
        "--max_features",
        type=int,
        default=20000,
        help="Maximum number of features for TF-IDF vectorizer"
    )
    
    parser.add_argument(
        "--ngram_range",
        type=int,
        nargs=2,
        default=[1, 2],
        metavar=('MIN', 'MAX'),
        help="N-gram range for TF-IDF (e.g., 1 2 for unigrams+bigrams)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    try:
        # Validate arguments
        validate_args(args)
        
        if args.verbose:
            print("🔧 Configuration:")
            print(f"   Data path: {args.data_path}")
            print(f"   Output dir: {args.output_dir}")
            print(f"   Test size: {args.test_size}")
            print(f"   Random state: {args.random_state}")
            print(f"   Max features: {args.max_features}")
            print(f"   N-gram range: {tuple(args.ngram_range)}")
            print()
        
        # Train the model
        model_path = train_and_save_baseline(
            data_path=args.data_path,
            output_dir=args.output_dir,
            test_size=args.test_size,
            random_state=args.random_state,
            max_features=args.max_features,
            ngram_range=tuple(args.ngram_range)
        )
        
        if args.verbose:
            print(f"✅ Training completed!")
            print(f"📁 Model saved to: {model_path}")
        
    except FileNotFoundError as e:
        print(f"❌ File error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"❌ Invalid argument: {e}", file=sys.stderr)
        parser.print_help()
        return 1
    except Exception as e:
        print(f"❌ Training failed: {e}", file=sys.stderr)
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())