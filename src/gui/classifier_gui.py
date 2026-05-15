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
from src.models.cnn import ImprovedCNN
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
        
        self.original_image = None # To hold the original image for inspection
        self.current_photo = None # To prevent garbage collection
        
        self.bg_color = kwargs.get('bg', '#f0f0f0')
        self.fg_color = kwargs.get('fg', '#333')
        self.btn_bg = "#88C0D0"
        self.btn_fg = "#2E3440"
        
        self.model = ImprovedCNN()
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load model from {model_path}. Error: {e}")
            
        self.create_widgets()

    def create_widgets(self):
        self.widget_font = ("Segoe UI", 12)
        
        self.result_label = tk.Label(self, text="Classification Result: ", font=self.widget_font, bg=self.bg_color, fg=self.fg_color)
        self.result_label.pack(side='top', pady=20)

        self.select_button = tk.Button(self, text="Select Image", command=self.load_image)
        self.select_button.config(
            font=("Segoe UI", 12, "bold"),
            borderwidth=0,
            highlightthickness=0,
            bd=0,
            bg=self.btn_bg,
            fg=self.btn_fg,
            padx=20,
            pady=10,
            cursor="hand2"
        )
        self.select_button.pack(side='bottom', pady=30)

        self.image_label = tk.Label(self, borderwidth=0, text="No Image Selected", font=self.widget_font, bg=self.bg_color, fg=self.fg_color)
        self.image_label.pack(side='top', pady=10, padx=10, expand=True)
        
        # Bind click event for image inspection
        self.image_label.bind("<Button-1>", self.inspect_image)

    def set_theme(self, bg_color, fg_color, btn_bg, btn_fg):
        self.bg_color = bg_color
        self.fg_color = fg_color
        self.btn_bg = btn_bg
        self.btn_fg = btn_fg
        
        self.configure(bg=bg_color)
        self.result_label.configure(bg=bg_color, fg=fg_color)
        self.image_label.configure(bg=bg_color, fg=fg_color)
        self.select_button.configure(bg=btn_bg, fg=btn_fg)

    def load_image(self):
        file_path = filedialog.askopenfilename(title="Select Image", filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
        if not file_path:
            return
            
        try:
            image = Image.open(file_path)
            self.original_image = image.copy() # Save for inspection
            
            display_image = image.copy()
            display_image.thumbnail((400, 400)) # Maintain aspect ratio for display
            self.current_photo = ImageTk.PhotoImage(display_image)
            
            self.image_label.config(image=self.current_photo, text="", cursor="hand2")
            
            result = self.classify_image(file_path)
            self.result_label.config(text=f"Classification Result:\n{result}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load/classify image:\n{str(e)}")

    def inspect_image(self, event):
        if self.original_image is None:
            return # No image to inspect
            
        base_img = self.original_image.copy()
        img_width = base_img.width
        img_height = base_img.height
            
        # Create a Toplevel window
        top = tk.Toplevel(self)
        top.title("Image Inspection & Zoom")
        top.configure(bg=self.bg_color)
        
        # Cap window size to screen size to prevent it from going off-screen
        screen_w = top.winfo_screenwidth() - 100
        screen_h = top.winfo_screenheight() - 100
        win_w = min(img_width, screen_w)
        win_h = min(img_height, screen_h)
        
        top.geometry(f"{win_w}x{win_h}")
        top.resizable(False, False) # Prevent empty spaces by locking window size
        
        # Canvas without scrollbars (Modern look)
        canvas = tk.Canvas(top, bg=self.bg_color, highlightthickness=0, cursor="fleur")
        canvas.pack(fill="both", expand=True)
        
        # Zoom state dictionary
        zoom_state = {"image_id": None, "scale": 1.0}
        zoom_focus = {"x": None, "y": None}
        
        def update_zoom(val):
            old_scale = zoom_state["scale"]
            new_scale = float(val)
            zoom_state["scale"] = new_scale
            
            # Use specific focus point if driven by mouse wheel, else use center of canvas
            if zoom_focus["x"] is not None and zoom_focus["y"] is not None:
                focus_x, focus_y = zoom_focus["x"], zoom_focus["y"]
            else:
                focus_x = canvas.winfo_width() / 2
                focus_y = canvas.winfo_height() / 2

            cx = canvas.canvasx(focus_x)
            cy = canvas.canvasy(focus_y)

            new_w = max(1, int(base_img.width * new_scale))
            new_h = max(1, int(base_img.height * new_scale))
            
            resample_filter = getattr(Image, 'LANCZOS', getattr(Image, 'ANTIALIAS', 1))
            resized_img = base_img.resize((new_w, new_h), resample_filter)
            
            photo = ImageTk.PhotoImage(resized_img)
            canvas.image = photo # PREVENT GARBAGE COLLECTION
            
            if zoom_state["image_id"] is None:
                zoom_state["image_id"] = canvas.create_image(0, 0, anchor="nw", image=photo)
            else:
                canvas.itemconfig(zoom_state["image_id"], image=photo)
                
            canvas.configure(scrollregion=canvas.bbox("all"))

            # Calculate movement to keep the focus point under the mouse
            if old_scale != new_scale:
                ratio = new_scale / old_scale
                new_cx = cx * ratio
                new_cy = cy * ratio
                
                target_x = new_cx - focus_x
                target_y = new_cy - focus_y
                
                # canvas.xview_moveto uses fractions (0.0 to 1.0)
                canvas.xview_moveto(target_x / new_w)
                canvas.yview_moveto(target_y / new_h)

        # Mouse wheel zoom binding
        def on_mouse_wheel(event):
            current_zoom = zoom_state["scale"]
            if event.delta > 0:
                new_zoom = min(current_zoom + 0.1, 5.0)
            else:
                new_zoom = max(current_zoom - 0.1, 1.0)
                
            # Set focus so update_zoom centers on the mouse cursor
            zoom_focus["x"] = event.x
            zoom_focus["y"] = event.y
            update_zoom(new_zoom)
            zoom_focus["x"] = None
            zoom_focus["y"] = None
            
        canvas.bind("<MouseWheel>", on_mouse_wheel)
        
        # Panning bindings (Hand tool)
        def on_button_press(event):
            canvas.scan_mark(event.x, event.y)

        def on_mouse_drag(event):
            canvas.scan_dragto(event.x, event.y, gain=1)
            
        canvas.bind("<ButtonPress-1>", on_button_press)
        canvas.bind("<B1-Motion>", on_mouse_drag)
        
        # Middle Click or Right Click to Reset
        def reset_view(event=None):
            update_zoom(1.0)
            canvas.xview_moveto(0)
            canvas.yview_moveto(0)
            
        canvas.bind("<Button-3>", reset_view) # Right click resets view
        canvas.bind("<Button-2>", reset_view) # Middle click resets view
        
        # Delay initial rendering slightly so canvas has correct winfo_width/height
        top.update_idletasks()
        update_zoom(1.0)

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
