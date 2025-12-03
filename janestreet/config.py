import os 
from pathlib import Path

KAGGLE = 'KAGGLE_URL_BASE' in os.environ

base_paths = {
      "KAGGLE": Path("/kaggle/input"),
}

if KAGGLE:
    base_path = base_paths["KAGGLE"]
    base_path_data = base_paths["KAGGLE"]
    PATH_DATA = base_path / "jane-street-real-time-market-data-forecasting"
    PATH_MODELS = Path("/kaggle/working/models")
    PATH_CODE = Path("/kaggle/working/code")
else:
   
    base_path = Path(".") # 当前目录
    PATH_DATA = base_path / "dummy_data_folder"
    PATH_MODELS = base_path / "dummy_models_folder"
    
    PATH_CODE = base_path / "dist/janestreet-0.1-py3-none-any.whl"

PATHS_DATA = {
    "train": PATH_DATA / "train",
    "valid": PATH_DATA / "valid",
    "test": PATH_DATA / "test",
}

WANDB_PROJECT = "kaggle_janestreet"

KAGGLE_USERNAME = "kernalmiu"
RANDOM_SEED = 42

COL_TARGET = "responder_6"
COL_ID = "symbol_id"
COL_DATE = "date_id"
COL_TIME = "time_id"
COL_WEIGHT = "weight"
COLS_RESPONDERS = [f"responder_{i}" for i in range(11)]
