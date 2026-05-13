import json
import os

def load_config(config_path="config.json"):
    if not os.path.exists(config_path):
        # Fallback if running from a subdirectory
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "config.json")
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    return config

config = load_config()
