import torch
import os
from src.utils.config import config, MODELS_DIR
from src.data.loader import get_data_loaders
from src.models.cnn import get_model
from .evaluator import evaluate_model

def run_evaluation_process(device_type="auto"):
    data_path = config["data_path_main"]
    input_size = config["input-size"]
    batch_size = config["batch-size"]

    _, _, test_loader, classes = get_data_loaders(data_path, input_size, batch_size)

    if device_type == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_type)
        
    print(f"Using device: {device} for Evaluation")

    experiments = [
        {"name": "Exp1_ImprovedCNN_Adam", "model_type": "improved_cnn"},
        {"name": "Exp2_ResNet18_Adam", "model_type": "resnet18"}
    ]
    
    for exp in experiments:
        exp_name = exp["name"]
        model_file = os.path.join(MODELS_DIR, f"model_{exp_name}.pth")
        
        try:
            model = get_model(model_name=exp["model_type"], num_classes=len(classes))
            model.to(device)
            model.load_state_dict(torch.load(model_file))
            evaluate_model(model, test_loader, device, classes, exp_name)
        except FileNotFoundError:
            print(f"Model file {model_file} not found. Please train the model first.")
