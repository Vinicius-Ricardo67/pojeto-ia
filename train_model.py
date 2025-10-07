from flask import Flask, render_template, request, jsonify
import random
import torch
import torch.nn as nn
import numpy as np
import json
import pickle
import os

app = Flask(__name__)

# Carregar intents e modelos
with open("data/intents.json", encoding="utf-8") as f:
    intents = json.load(f)

with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("models/idx_to_tag.pkl", "rb") as f:
    idx_to_tag = pickle.load(f)

input_dim = len(vectorizer.get_feature_names_out())
num_classes = len(intents["intents"])

class Classifier(nn.Module):
    def __init__(self, input_dim, hidden=32, output_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim)
        )
    def forward(self, x):
        return self.net(x)

# Carregar cada modelo treinado
models = []
for idx in range(num_classes):
    m = Classifier(input_dim, hidden=32, output_dim=1)
    m.load_state_dict(torch.load(f"models/model_{idx}.pth"))
    m.eval()
    models.append(m)

def predict(text):
    vec = vectorizer.transform([text]).toarray()
    x_t = torch.tensor(vec, dtype=torch.float32)
    scores = [torch.sigmoid(m(x_t)).item() for m in models]
    best_idx = int(np.argmax(scores))
    return idx_to_tag[best_idx]

def gerar_resposta(user_input):
    intent_tag = predict(user_input)
    for intent in intents["intents"]:
        if intent["tag"] == intent_tag:
            return random.choice(intent["responses"])
    return "Desculpa, não entendi."

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat_api():
    data = request.get_json(force=True)
    msg = data.get("message", "")
    resposta = gerar_resposta(msg)
    return jsonify({"reply": resposta})

if __name__ == "__main__":
    app.run(debug=True)
