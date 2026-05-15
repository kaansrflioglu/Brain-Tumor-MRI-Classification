import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
from torchvision import transforms
from src.models.cnn import SimpleCNN
from src.utils.config import config, MODELS_DIR

image_size = config['input-size']
data_path_main = os.path.join(root_dir, config['data_path_main'])
model_path = os.path.join(MODELS_DIR, "model.pth")

class ImageClassifierGUI(tk.Frame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.result_label = None
        self.image_label = None
        self.select_button = None
        
        self.bg_color = kwargs.get('bg', '#f0f0f0')
        
        self.model = SimpleCNN()
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load model from {model_path}. Error: {e}")
            
        self.create_widgets()

    def create_widgets(self):
        widget_style = {
            'font': ("Segoe UI", 12),
            'bg': self.bg_color,
            'fg': '#D8DEE9',
        }

        self.result_label = tk.Label(self, text="Classification Result: ", **widget_style)
        self.result_label.pack(side='top', pady=20)

        self.select_button = tk.Button(self, text="Select Image", command=self.load_image)
        self.select_button.config(
            font=("Segoe UI", 12, "bold"),
            borderwidth=0,
            highlightthickness=0,
            bd=0,
            bg="#88C0D0",
            fg="#2E3440",
            padx=20,
            pady=10
        )
        self.select_button.pack(side='bottom', pady=30)

        self.image_label = tk.Label(self, borderwidth=0, text="No Image Selected", **widget_style)
        self.image_label.pack(side='top', pady=10, padx=10, expand=True)

    def load_image(self):
        file_path = filedialog.askopenfilename(title="Select Image", filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
        if not file_path:
            return
            
        try:
            image = Image.open(file_path)
            display_image = image.copy()
            display_image.thumbnail((400, 400)) # Maintain aspect ratio for display
            photo = ImageTk.PhotoImage(display_image)
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo
            
            result = self.classify_image(file_path)
            self.result_label.config(text=f"Classification Result:\n{result}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to classify image:\n{str(e)}")

    def classify_image(self, image_path):
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        input_image = transform(Image.open(image_path).convert("RGB"))
        input_image = input_image.unsqueeze(0)

        with torch.no_grad():
            output = self.model(input_image)

        _, predicted_class = output.max(1)
        predicted_class_idx = predicted_class.item()

        class_folders = [folder for folder in os.listdir(data_path_main) if
                         os.path.isdir(os.path.join(data_path_main, folder))]

        if 0 <= predicted_class_idx < len(class_folders):
            predicted_class_name = class_folders[predicted_class_idx]
        else:
            predicted_class_name = "Unknown Class"

        probabilities = torch.nn.functional.softmax(output, dim=1)[0]
        confidence_scores = [f"{class_folders[i]}: {probabilities[i]:.2%}" for i in range(len(class_folders))]

        result_text = f"{predicted_class_name}\n\n" + "\n".join(confidence_scores)
        return result_text
