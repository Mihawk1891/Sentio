import argparse
import sys
from src.simple_train_transformer import simple_train_transformer

def main():
    parser = argparse.ArgumentParser(description="Simple transformer training")
    parser.add_argument("--data_path", required=True, help="Path to CSV file")
    parser.add_argument("--output_dir", default="models/simple_transformer", help="Output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    try:
        model_path = simple_train_transformer(
            data_path=args.data_path,
            output_dir=args.output_dir
        )
        
        if args.verbose:
            print(f"✅ Training completed!")
            print(f"📁 Model saved to: {model_path}")
    except Exception as e:
        print(f"❌ Training failed: {e}", file=sys.stderr)
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())