import torch
from .metrics import calculate_metrics, plot_and_save_confusion_matrix

def evaluate_model(model, test_loader, device, class_names, exp_name="default"):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = calculate_metrics(all_labels, all_preds)
    
    import os
    from src.utils.config import RESULTS_DIR
    save_file = os.path.join(RESULTS_DIR, f"evaluation_results_{exp_name}.txt")

    print(f"\n--- Results for {exp_name} ---")
    print(f"Test Accuracy: {metrics['accuracy']:.2f}%")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1']:.4f}")

    with open(save_file, "w") as file:
        file.write(f"Results for {exp_name}\n")
        file.write(f"Test Accuracy: {metrics['accuracy']:.2f}%\n")
        file.write(f"Precision: {metrics['precision']:.4f}\n")
        file.write(f"Recall: {metrics['recall']:.4f}\n")
        file.write(f"F1-Score: {metrics['f1']:.4f}\n")
    
    plot_and_save_confusion_matrix(all_labels, all_preds, class_names, exp_name)
    print(f"Confusion matrix saved as confusion_matrix_{exp_name}.png")
    
    return metrics
