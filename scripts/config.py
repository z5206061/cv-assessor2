import json

def load_config(path="config.json"):
    """  
    Get config variables
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except Exception as e:
        print(f"Error opening config file: {e}")
    
    return config