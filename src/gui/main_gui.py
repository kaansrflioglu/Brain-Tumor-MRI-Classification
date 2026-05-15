import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import tkinter as tk
from tkinter import ttk
from src.gui.classifier_gui import ImageClassifierGUI

class MainApplication(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Brain Tumor MRI Classification")
        self.geometry("900x600")
        self.configure(bg="#2E3440") # Dark theme background
        
        # Style configuration
        self.style = ttk.Style(self)
        if "clam" in self.style.theme_names():
            self.style.theme_use("clam")
        
        # Configure colors (Nord theme inspired)
        self.bg_color = "#2E3440"
        self.sidebar_color = "#3B4252"
        self.text_color = "#D8DEE9"
        self.accent_color = "#88C0D0"
        
        self.style.configure("Sidebar.TFrame", background=self.sidebar_color)
        self.style.configure("Main.TFrame", background=self.bg_color)
        self.style.configure("Title.TLabel", background=self.bg_color, foreground=self.accent_color, font=("Segoe UI", 24, "bold"))
        self.style.configure("Sidebar.TButton", 
                             background=self.sidebar_color, 
                             foreground=self.text_color, 
                             font=("Segoe UI", 12),
                             borderwidth=0, focuscolor=self.sidebar_color)
        self.style.map("Sidebar.TButton",
                       background=[('active', '#4C566A')])
                       
        self.create_widgets()
        
    def create_widgets(self):
        # Sidebar
        self.sidebar = ttk.Frame(self, style="Sidebar.TFrame", width=200)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        
        title_lbl = tk.Label(self.sidebar, text="MRI\nAnalyzer", bg=self.sidebar_color, fg=self.accent_color, font=("Segoe UI", 20, "bold"))
        title_lbl.pack(pady=30)
        
        buttons = [
            ("Classification", lambda: self.show_frame(self.classifier_frame)),
        ]
        
        for text, cmd in buttons:
            btn = ttk.Button(self.sidebar, text=text, command=cmd, style="Sidebar.TButton")
            btn.pack(fill="x", pady=5, padx=10, ipady=5)
            
        # Main content area
        self.main_content = ttk.Frame(self, style="Main.TFrame")
        self.main_content.pack(side="right", fill="both", expand=True)
        
        # Initialize Frames
        self.classifier_frame = tk.Frame(self.main_content, bg=self.bg_color)
        
        self.frames = [self.classifier_frame]
        
        self.setup_classifier_frame()
        self.show_frame(self.classifier_frame)
        
    def setup_classifier_frame(self):
        lbl = ttk.Label(self.classifier_frame, text="Image Classification", style="Title.TLabel")
        lbl.pack(pady=20)
        
        # Embedded classifier GUI
        classifier = ImageClassifierGUI(self.classifier_frame, bg=self.bg_color)
        classifier.pack(fill="both", expand=True)

    def show_frame(self, frame_to_show):
        for frame in self.frames:
            frame.pack_forget()
        frame_to_show.pack(fill="both", expand=True)

if __name__ == "__main__":
    app = MainApplication()
    app.mainloop()
