import json
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

def load_config(config_path="config.json"):
    if not os.path.exists(config_path):
        # Fallback if running from a subdirectory
        config_path = os.path.join(ROOT_DIR, "config.json")
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    return config

config = load_config()

OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

for d in [MODELS_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)
