import os
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
DATASET_PATH = os.path.join(DATA_DIR, "mindscope_dataset.csv")
RANDOM_STATE = 42
