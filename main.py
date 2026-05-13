from src.training.experiments import run_train_process
from src.evaluation.run import run_evaluation_process

if __name__ == "__main__":
    print("Starting Training Process...")
    run_train_process()
    print("\nStarting Evaluation Process...")
    run_evaluation_process()
