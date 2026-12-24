import json
from pathlib import Path
from enum import Enum

import numpy as np


def make_serializable(value):
    if isinstance(value, Enum):
        return value.name

    if isinstance(value, np.generic):
        return make_serializable(value.item())

    if isinstance(value, np.ndarray):
        return make_serializable(value.tolist())

    if isinstance(value, dict):
        return {
            str(make_serializable(key)): make_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_serializable(item) for item in value]

    if isinstance(value, set):
        return [make_serializable(item) for item in sorted(value, key=str)]

    return value


def save_json(data, path):
    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    
    with path.open("w", encoding="utf-8") as file:
        json.dump(make_serializable(data), file, indent=2, allow_nan=False)


def load_json(path):
    path = Path(path)
    
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)