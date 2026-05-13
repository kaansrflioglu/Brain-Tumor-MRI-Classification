import torch
from src.utils.config import config
from src.data.loader import get_data_loaders
from src.models.cnn import SimpleCNN
from .evaluator import evaluate_model

def run_evaluation_process():
    data_path = config["data_path_main"]
    input_size = config["input-size"]
    batch_size = config["batch-size"]

    _, _, test_loader, classes = get_data_loaders(data_path, input_size, batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiments = ["Exp1_Adam", "Exp2_SGD"]
    
    for exp in experiments:
        try:
            model = SimpleCNN(num_classes=len(classes))
            model.to(device)
            model.load_state_dict(torch.load(f"model_{exp}.pth"))
            evaluate_model(model, test_loader, device, classes, exp)
        except FileNotFoundError:
            print(f"Model file model_{exp}.pth not found. Please train the model first.")
