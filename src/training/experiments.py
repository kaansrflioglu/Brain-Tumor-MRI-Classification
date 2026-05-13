import torch
from torch import nn
import torch.optim as optim
import matplotlib.pyplot as plt
import shutil
from src.utils.config import config
from src.data.loader import get_data_loaders
from src.models.cnn import SimpleCNN
from .trainer import train_epoch, validate_epoch

def run_train_process():
    data_path = config["data_path_main"]
    input_size = config["input-size"]
    batch_size = config["batch-size"]
    epochs = config["epochs"]

    train_loader, val_loader, _, classes = get_data_loaders(data_path, input_size, batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiments = [
        {"name": "Exp1_Adam", "optimizer": "Adam", "lr": 0.0001},
        {"name": "Exp2_SGD", "optimizer": "SGD", "lr": 0.001}
    ]

    all_history = {}

    for exp in experiments:
        print(f"\n--- Starting Experiment: {exp['name']} ---")
        model = SimpleCNN(num_classes=len(classes))
        model.to(device)

        if exp["optimizer"] == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=exp["lr"])
        else:
            optimizer = optim.SGD(model.parameters(), lr=exp["lr"], momentum=0.9)

        criterion = nn.CrossEntropyLoss()

        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        save_file = f"training_results_{exp['name']}.txt"

        for epoch in range(epochs):
            t_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            v_loss, v_acc = validate_epoch(model, val_loader, criterion, device)
            
            history["train_loss"].append(t_loss)
            history["val_loss"].append(v_loss)
            history["val_acc"].append(v_acc)
            
            print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {t_loss:.4f}, Val Loss: {v_loss:.4f}, Val Accuracy: {v_acc:.2f}%")
            with open(save_file, "a") as file:
                file.write(f"Epoch {epoch + 1}/{epochs}, Train Loss: {t_loss:.4f}, Val Loss: {v_loss:.4f}, Val Accuracy: {v_acc:.2f}%\n")
        
        torch.save(model.state_dict(), f"model_{exp['name']}.pth")
        all_history[exp['name']] = history

    # Save the first experiment's model as model.pth for GUI compatibility
    shutil.copy(f"model_{experiments[0]['name']}.pth", "model.pth")

    # Plot Loss Curves
    plt.figure(figsize=(10, 5))
    for exp_name, hist in all_history.items():
        plt.plot(hist["train_loss"], label=f"{exp_name} - Train Loss")
        plt.plot(hist["val_loss"], label=f"{exp_name} - Val Loss", linestyle='--')
    
    plt.title("Training and Validation Loss Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("loss_curves.png")
    plt.close()
    
    print("\nTraining completed. Loss curves saved as loss_curves.png")
