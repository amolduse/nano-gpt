import gradio as gr
import torch
from torch.nn import functional as F
import tiktoken
from model import GPT, GPTConfig

# Load model
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'

print(f"Using device: {device}")

# Initialize model
config = GPTConfig()
model = GPT(config)

# Load weights
try:
    model.load_state_dict(torch.load("model.pt", map_location=device))
    print("Model loaded successfully.")
except FileNotFoundError:
    print("model.pt not found. Please train the model first.")

model.to(device)
model.eval()

# Tokenizer
enc = tiktoken.get_encoding('gpt2')

def generate_text(start_text, max_new_tokens=50, temperature=1.0, top_k=50):
    if not start_text:
        return "Please enter some text."
    
    # Encode input
    start_ids = enc.encode(start_text)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    # Generate
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # crop context if needed
            idx_cond = x if x.size(1) <= config.block_size else x[:, -config.block_size:]
            
            # forward
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            # top-k
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            x = torch.cat((x, idx_next), dim=1)
            
    # Decode
    output_tokens = x[0].tolist()
    decoded = enc.decode(output_tokens)
    return decoded

# Gradio Interface
iface = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(lines=2, placeholder="Enter your prompt here..."),
        gr.Slider(minimum=10, maximum=200, value=50, step=1, label="Max New Tokens"),
        gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temperature"),
        gr.Slider(minimum=1, maximum=100, value=50, step=1, label="Top K")
    ],
    outputs="text",
    title="GPT-2 Text Generation",
    description="Generate text using a custom trained GPT-2 model."
)

if __name__ == "__main__":
    iface.launch()
