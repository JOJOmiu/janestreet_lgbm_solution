"""Kaggle datasets utility functions.

This module provides utility functions for updating and uploading Kaggle datasets.
(Windows Compatible Version)
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

from .config import KAGGLE_USERNAME, base_path
from .utils import run_shell_command


def update_dataset(dataset_id: str, source_path: str) -> None:
    """Updates a Kaggle dataset with specific subfolders.

    Args:
        dataset_id (str): The ID of the Kaggle dataset (e.g., "username/dataset-name").
        source_path (str): The local path where the dataset files are stored.
    """
    original_source_path = Path(source_path)
    
    temp_base = Path(tempfile.gettempdir())
    temp_dir = temp_base / "kaggle_janestreet_models_upload"

    # Create a temporary directory for uploading
    if temp_dir.exists():
        try:
            shutil.rmtree(temp_dir)  # Clean up if it already exists
        except Exception as e:
            print(f"Warning: Could not clean temp dir {temp_dir}: {e}")
    
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Copy only the desired subfolders to the temporary directory
    for folder_name in ["full", "data_processors"]:
        src = original_source_path / folder_name
        dest = temp_dir / folder_name  # Flatten structure if necessary
        if src.exists():
            shutil.copytree(src, dest)
        else:
            print(f"Warning: Folder '{src}' does not exist and won't be uploaded.")

    # Debug: List files in temp_dir to ensure they exist
    print(f"Files in temp_dir ({temp_dir}):")
    for root, _, files in os.walk(temp_dir):
        for file in files:
            print(os.path.join(root, file))

   
    metadata = {
        "id": f"{KAGGLE_USERNAME}/{dataset_id}",
        "title": dataset_id,
        "isPrivate": True,
        "licenses": [{"name": "unknown"}]
    }
    
    metadata_path = temp_dir / 'dataset-metadata.json'
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f)

    # Update the Kaggle dataset
    # [Windows适配] 使用双引号包裹路径，防止路径中有空格导致命令失败
    command = f'kaggle datasets version -p "{temp_dir}" -m "Updated dataset" -r zip'
    
    print(f"Running command: {command}")
    os.system(command)

    # Clean up temporary directory
    try:
        shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"Warning: Failed to cleanup temp dir: {e}")


def upload_code(dataset_id: str, source_path: str) -> None:
    """Uploads a Python package to a Kaggle dataset.

    Args:
        dataset_id (str): The ID of the Kaggle dataset (e.g., "username/dataset-name").
        source_path (str): The local path where the Python package is stored.
    """
    # 1. 运行 setup.py 打包代码
    print("Building package...")
    # 这里不需要切换目录，因为我们默认在根目录下运行脚本
    run_shell_command("python setup.py sdist bdist_wheel")

    original_source_path = Path(source_path)
    
    # 2. 创建临时目录
    temp_dir = Path(tempfile.mkdtemp())
    try:
        # 复制 .whl 文件到临时目录
        if original_source_path.exists():
             shutil.copy(original_source_path, temp_dir)
        else:
            print(f"Error: Source file {original_source_path} not found!")
            # 如果找不到文件，通常是因为路径拼接问题，或者 setup.py 没跑成功
            return

        source_path_temp = temp_dir

        # 3. 生成元数据
        metadata = {
            "id": f"{KAGGLE_USERNAME}/{dataset_id}",
            "title": dataset_id,
            "isPrivate": True,
            "licenses": [{"name": "unknown"}]
        }

        metadata_path = source_path_temp / 'dataset-metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f)

       
        print(f"Uploading to {KAGGLE_USERNAME}/{dataset_id}...")
        command = f'kaggle datasets version -p "{source_path_temp}" -m "Updated dataset"'
       
        run_shell_command(command)

    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"Warning: Failed to cleanup temp dir: {e}")