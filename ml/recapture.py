import os
import sys
import shutil
import subprocess

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "custom_dataset")

def main():
    if len(sys.argv) < 2:
        print("Usage: python ml/recapture.py <LETTER1> <LETTER2> ...")
        print("Example: python ml/recapture.py T Y")
        return

    letters = [arg.upper() for arg in sys.argv[1:]]
    
    print("=" * 60)
    print(f"  SignVision Recapture Utility: Resetting letters {letters}")
    print("=" * 60)
    
    for letter in letters:
        if len(letter) != 1 or not letter.isalpha():
            print(f"Error: '{letter}' is not a valid alphabet letter. Skipping.")
            continue
            
        class_dir = os.path.join(DATA_DIR, letter)
        if os.path.exists(class_dir):
            print(f"Clearing existing samples in: {class_dir}")
            shutil.rmtree(class_dir)
        os.makedirs(class_dir, exist_ok=True)
        
    print("\nStarting capture utility...")
    # Run capture_data.py
    subprocess.run(["python", "ml/capture_data.py"])

if __name__ == "__main__":
    main()
