from huggingface_hub import HfApi, create_repo

# Configuration
# Replace with your Hugging Face username and desired model name
hf_username = "YOUR_USERNAME" 
model_name = "gpt2-custom-training" 
repo_id = f"{hf_username}/{model_name}"

# Initialize API
api = HfApi()

# Create the repository (if it doesn't exist)
try:
    create_repo(repo_id, repo_type="model", exist_ok=True)
    print(f"Repository {repo_id} created or already exists.")
except Exception as e:
    print(f"Error creating repository: {e}")

# Upload files
print("Uploading files...")
try:
    api.upload_file(
        path_or_fileobj="model.pt",
        path_in_repo="model.pt",
        repo_id=repo_id,
        repo_type="model"
    )
    api.upload_file(
        path_or_fileobj="model.py",
        path_in_repo="model.py",
        repo_id=repo_id,
        repo_type="model"
    )
    # Uploading config/requirements is also good practice
    api.upload_file(
        path_or_fileobj="requirements.txt",
        path_in_repo="requirements.txt",
        repo_id=repo_id,
        repo_type="model"
    )
    print("Upload complete!")
    print(f"View your model at: https://huggingface.co/{repo_id}")
except Exception as e:
    print(f"Error uploading files: {e}")
