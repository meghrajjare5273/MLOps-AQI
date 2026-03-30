import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(
    path_or_fileobj="model.pkl",
    path_in_repo="model.pkl",
    repo_id="meghrajjare5273/stock-forecast",
    repo_type="model",
)
print("Model pushed to Hugging Face Hub.")