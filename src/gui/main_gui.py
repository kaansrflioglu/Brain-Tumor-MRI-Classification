import os
import sys
import winreg

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import tkinter as tk
from tkinter import ttk
from src.gui.classifier_gui import ImageClassifierGUI

def is_dark_theme_os():
    try:
        registry = winreg.ConnectRegistry(None, winreg.HKEY_CURRENT_USER)
        key = winreg.OpenKey(registry, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return value == 0
    except Exception:
        return True # Default to dark on error or non-Windows

class MainApplication(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Brain Tumor MRI Classification")
        self.geometry("800x650")
        
        # State (Auto-detect OS Theme)
        self.is_dark_theme = is_dark_theme_os()
        
        # Theme palettes
        self.themes = {
            "dark": {
                "bg": "#2E3440",
                "fg": "#D8DEE9",
                "accent": "#88C0D0",
                "btn_bg": "#88C0D0",
                "btn_fg": "#2E3440",
                "header_bg": "#3B4252"
            },
            "light": {
                "bg": "#ECEFF4",
                "fg": "#2E3440",
                "accent": "#5E81AC",
                "btn_bg": "#5E81AC",
                "btn_fg": "#ECEFF4",
                "header_bg": "#D8DEE9"
            }
        }
        
        # Style configuration
        self.style = ttk.Style(self)
        if "clam" in self.style.theme_names():
            self.style.theme_use("clam")
            
        self.create_widgets()
        self.apply_theme() # Apply initial theme
        
    def create_widgets(self):
        # Header Frame
        self.header_frame = tk.Frame(self)
        self.header_frame.pack(side="top", fill="x")
        
        self.title_label = tk.Label(self.header_frame, text="Brain Tumor MRI Analyzer", font=("Segoe UI", 20, "bold"))
        self.title_label.pack(side="left", padx=20, pady=15)
        
        self.theme_btn = tk.Button(self.header_frame, command=self.toggle_theme, width=18,
                                   font=("Segoe UI", 10, "bold"), borderwidth=0, cursor="hand2")
        self.theme_btn.pack(side="right", padx=10, pady=15, ipady=5)
        
        # Main content area
        self.main_content = tk.Frame(self)
        self.main_content.pack(side="top", fill="both", expand=True)
        
        # Embedded classifier GUI
        self.classifier = ImageClassifierGUI(self.main_content)
        self.classifier.pack(fill="both", expand=True)

    def toggle_theme(self):
        self.is_dark_theme = not self.is_dark_theme
        self.apply_theme()
        
    def apply_theme(self):
        theme_key = "dark" if self.is_dark_theme else "light"
        palette = self.themes[theme_key]
        
        # Window background
        self.configure(bg=palette["bg"])
        
        # Header
        self.header_frame.configure(bg=palette["header_bg"])
        self.title_label.configure(bg=palette["header_bg"], fg=palette["accent"])
        
        # Theme Button
        btn_text = "Light Theme ☀️" if self.is_dark_theme else "Dark Theme 🌙"
        self.theme_btn.configure(
            text=btn_text, 
            bg=palette["btn_bg"], 
            fg=palette["btn_fg"],
            activebackground=palette["accent"],
            activeforeground=palette["bg"]
        )
        
        # Main content
        self.main_content.configure(bg=palette["bg"])
        
        # Classifier GUI
        self.classifier.set_theme(
            bg_color=palette["bg"],
            fg_color=palette["fg"],
            btn_bg=palette["btn_bg"],
            btn_fg=palette["btn_fg"]
        )

if __name__ == "__main__":
    app = MainApplication()
    app.mainloop()
