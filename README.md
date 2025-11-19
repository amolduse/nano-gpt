# Custom GPT-2 Training and Deployment

This repository contains code for training a custom GPT-2 model, running a local inference interface with Gradio, and deploying the model to Hugging Face Hub and Spaces.

## Project Structure

- `model.py`: The GPT-2 model architecture definition (PyTorch).
- `train_get2-8-init.py`: Script to train the model on `input.txt`.
- `app.py`: A Gradio web interface for generating text with the trained model.
- `upload_to_hf.py`: Helper script to upload the trained model to Hugging Face Model Hub.
- `deploy_to_spaces.py`: Helper script to deploy the Gradio app to Hugging Face Spaces.
- `requirements.txt`: Python dependencies.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Data**:
    Ensure you have an `input.txt` file in the root directory. This file should contain the text data you want to train your model on.

## Training

To train the model, run the training script:

```bash
python train_get2-8-init.py
```

This script will:
- Load data from `input.txt`.
- Train the GPT-2 model.
- Save the trained weights to `model.pt`.
- Print training loss and generate sample text periodically.

## Local Inference

Once trained, you can interact with the model using the Gradio app:

```bash
python app.py
```

This will launch a local web server (usually at `http://127.0.0.1:7860`) where you can input text and generate completions.

## Hugging Face Deployment

### Prerequisites

- A Hugging Face account.
- `huggingface_hub` installed and logged in:
  ```bash
  pip install huggingface_hub
  huggingface-cli login
  ```

### Upload Model to Hub

To upload your trained model (`model.pt`) and code to the Hugging Face Model Hub:

1.  Edit `upload_to_hf.py` and set your `hf_username`.
2.  Run the script:
    ```bash
    python upload_to_hf.py
    ```

### Deploy to Spaces

To deploy your interactive Gradio app to Hugging Face Spaces:

1.  Edit `deploy_to_spaces.py` and set your `hf_username`.
2.  Run the script:
    ```bash
    python deploy_to_spaces.py
    ```

This will create a new Space and upload the necessary files. You can then view your running app on your Hugging Face profile.
