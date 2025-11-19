from huggingface_hub import HfApi, create_repo

# Configuration
# Replace with your Hugging Face username and desired space name
hf_username = "YOUR_USERNAME"
space_name = "gpt2-text-gen-space"
repo_id = f"{hf_username}/{space_name}"

# Initialize API
api = HfApi()

# Create the Space (if it doesn't exist)
try:
    create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio", # Specify the SDK (gradio, streamlit, docker, static)
        exist_ok=True
    )
    print(f"Space {repo_id} created or already exists.")
except Exception as e:
    print(f"Error creating space: {e}")

# Upload files
print("Uploading files to Space...")
try:
    # Upload app.py
    api.upload_file(
        path_or_fileobj="app.py",
        path_in_repo="app.py",
        repo_id=repo_id,
        repo_type="space"
    )
    # Upload model.py (dependency)
    api.upload_file(
        path_or_fileobj="model.py",
        path_in_repo="model.py",
        repo_id=repo_id,
        repo_type="space"
    )
    # Upload requirements.txt
    api.upload_file(
        path_or_fileobj="requirements.txt",
        path_in_repo="requirements.txt",
        repo_id=repo_id,
        repo_type="space"
    )
    # Upload the model weights
    # Note: For very large models, it's often better to host the model in a Model Repo
    # and load it from there, but for this size (~500MB), uploading to Space is fine.
    print("Uploading model.pt (this may take a while)...")
    api.upload_file(
        path_or_fileobj="model.pt",
        path_in_repo="model.pt",
        repo_id=repo_id,
        repo_type="space"
    )
    
    print("Upload complete!")
    print(f"View your Space at: https://huggingface.co/spaces/{repo_id}")
except Exception as e:
    print(f"Error uploading files: {e}")
