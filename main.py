import argparse
import sys
import torch
from src.training.experiments import run_train_process
from src.evaluation.run import run_evaluation_process

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brain Tumor MRI Classification")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], 
                        help="Device to use for training/evaluation (auto, cpu, cuda)")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("Hata: '--device cuda' seçtiniz ancak sisteminizdeki PyTorch CUDA desteklemiyor veya uyumlu bir GPU bulunamadı.")
        print("Lütfen CUDA destekli PyTorch yükleyin veya '--device cpu' (veya varsayılan ayar) ile çalıştırın.")
        sys.exit(1)

    print("Starting Training Process...")
    run_train_process(device_type=args.device)
    print("\nStarting Evaluation Process...")
    run_evaluation_process(device_type=args.device)
