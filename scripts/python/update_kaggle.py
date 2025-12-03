
from janestreet.setup_env import setup_environment
setup_environment(track=False)
from janestreet.kaggle import update_dataset, upload_code
from janestreet.config import PATH_MODELS, PATH_CODE


upload_code("janestreet2025-code", PATH_CODE)