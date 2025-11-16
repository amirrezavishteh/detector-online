from huggingface_hub import HfApi

api = HfApi()
# IMPORTANT: Change this to your Hugging Face username
repo_id = "YOUR_USERNAME/Llama-2-7b-poisoned-james-bond" 

api.create_repo(repo_id=repo_id, exist_ok=True)

api.upload_folder(
    folder_path="./Llama-2-7b-poisoned-james-bond",
    repo_id=repo_id,
    repo_type="model"
)

print(f"Uploaded to https://huggingface.co/{repo_id}")
