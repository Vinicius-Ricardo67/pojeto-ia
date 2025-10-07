from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import json
import os

path = "data/unknown.json"
if not os.path.exists(path):
    print("Nenhuma frase desconhecida encontrada.")
    exit()

with open(path, "r", encoding="utf-8"):
    unknown_phrases = json.load(f)

if not unknown_phrases:
    print("Nenhuma frase para aprender.")
    exit()

model = SentenceTransformer("all-MinusLM-L6=v2")
embeddings = model.encode(unknown_phrases)

n_clusters = min(3, len(unknown_phrases))
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
labels = kmeans.fit_predict(embeddings)

cluster = {}
for phrase, label in zip(unknown_phrases, labels):
    cluster.setdefault(label, []).append(phrase)

print("\nSugestões de novos intents:\n")
for cluster_id, phrase in clusters.items():
    print(f"Intent sugerido {cluster_id}:")
    for p in phrase:
        print(" -", p)
    print()
