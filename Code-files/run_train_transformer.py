#!/usr/bin/env python3
"""
Fine-tune transformer model and save into models/transformer.

Usage:
    python train_transformer_cli.py --data_path data/replies.csv
    python train_transformer_cli.py --data_path data/replies.csv --model_name bert-base-uncased --num_train_epochs 5 --verbose
"""
import argparse
import os
import sys
from src.train_transformer import fine_tune_transformer

def validate_args(args):
    """Validate command line arguments."""
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data file not found: {args.data_path}")
    
    if args.num_train_epochs <= 0:
        raise ValueError("num_train_epochs must be positive")
    
    if args.per_device_train_batch_size <= 0:
        raise ValueError("per_device_train_batch_size must be positive")
    
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    
    if args.max_length <= 0:
        raise ValueError("max_length must be positive")

def print_training_summary(args):
    """Print a summary of training configuration."""
    print("🚀 Starting Transformer Fine-tuning")
    print("=" * 50)
    print(f"Model: {args.model_name}")
    print(f"Data: {args.data_path}")
    print(f"Output: {args.output_dir}")
    print(f"Epochs: {args.num_train_epochs}")
    print(f"Batch size: {args.per_device_train_batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Max sequence length: {args.max_length}")
    print("=" * 50)

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a transformer model for reply classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--data_path", 
        required=True,
        help="Path to CSV file with text and label columns"
    )
    
    # Model configuration
    parser.add_argument(
        "--output_dir", 
        default="models/transformer",
        help="Directory to save the fine-tuned model"
    )
    
    parser.add_argument(
        "--model_name", 
        default="distilbert-base-uncased",
        help="HuggingFace model identifier (e.g., distilbert-base-uncased, bert-base-uncased)"
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--num_train_epochs", 
        type=int, 
        default=3,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--per_device_train_batch_size", 
        type=int, 
        default=8,
        help="Batch size per device during training"
    )
    
    parser.add_argument(
        "--per_device_eval_batch_size", 
        type=int, 
        default=16,
        help="Batch size per device during evaluation"
    )
    
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=2e-5,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--max_length", 
        type=int, 
        default=128,
        help="Maximum sequence length for tokenization"
    )
    
    parser.add_argument(
        "--warmup_steps", 
        type=int, 
        default=500,
        help="Number of warmup steps for learning rate scheduler"
    )
    
    parser.add_argument(
        "--weight_decay", 
        type=float, 
        default=0.01,
        help="Weight decay for optimization"
    )
    
    # Optional arguments
    parser.add_argument(
        "--eval_strategy",
        choices=["no", "steps", "epoch"],
        default="epoch",
        help="Evaluation strategy during training"
    )
    
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save checkpoint every X steps"
    )
    
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=100,
        help="Log training metrics every X steps"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Push the trained model to HuggingFace Hub"
    )
    
    parser.add_argument(
        "--hub_model_id",
        type=str,
        help="HuggingFace Hub model ID for pushing"
    )
    
    args = parser.parse_args()
    
    try:
        # Validate arguments
        validate_args(args)
        
        if args.verbose:
            print_training_summary(args)
        
        # Fine-tune the transformer
        model_path = fine_tune_transformer(
            data_path=args.data_path,
            output_dir=args.output_dir,
            model_name=args.model_name,
            num_train_epochs=args.num_train_epochs,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            eval_strategy=args.eval_strategy,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            push_to_hub=args.push_to_hub,
            hub_model_id=args.hub_model_id,
            verbose=args.verbose
        )
        
        if args.verbose:
            print(f"✅ Fine-tuning completed!")
            print(f"📁 Model saved to: {model_path}")
        
    except FileNotFoundError as e:
        print(f"❌ File error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"❌ Invalid argument: {e}", file=sys.stderr)
        parser.print_help()
        return 1
    except Exception as e:
        print(f"❌ Fine-tuning failed: {e}", file=sys.stderr)
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())