import os
import requests
import torch
import gradio as gr
from transformers import RobertaTokenizer, RobertaForSequenceClassification

MODEL_NAME = "roberta-base"
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Download model from Google Drive
# =========================
# Replace with your actual Google Drive direct download link
MODEL_URL = "https://drive.google.com/file/d/1SKfT90_8JOmlSF8dPgM0sIYRuPCF-MwV/view?usp=sharing"
MODEL_PATH = "best_roberta_model.pt"

if not os.path.exists(MODEL_PATH):
    print("📥 Downloading model from Google Drive...")
    response = requests.get(MODEL_URL, allow_redirects=True)
    with open(MODEL_PATH, "wb") as f:
        f.write(response.content)
    print("✅ Model downloaded successfully.")

# =========================
# Load tokenizer & model
# =========================
tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# =========================
# Prediction function
# =========================
def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()

    label = "Hate" if pred == 1 else "Not Hate"
    confidence = probs[0][pred].item()
    return {label: confidence}

# =========================
# Gradio UI
# =========================
demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=3, placeholder="Enter a sentence..."),
    outputs=gr.Label(num_top_classes=2),
    title="RoBERTa Hate Speech Detector",
    description="Detect Hate vs Not Hate in text"
)

demo.launch(server_name="0.0.0.0", server_port=8080)
