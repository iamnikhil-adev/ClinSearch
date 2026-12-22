import json
import time
import torch
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
model = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder")
model.eval()

with open("data/beir/scifact/corpus.jsonl", encoding="utf-8") as f:
    lines = [json.loads(line) for _, line in zip(range(32), f)]

texts = [f"{l['title']}\n\n{l['text']}" for l in lines]
t0 = time.perf_counter()
enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
print(f"Tokenization shape: {enc['input_ids'].shape} in {time.perf_counter() - t0:.3f}s")

t1 = time.perf_counter()
with torch.inference_mode():
    out = model(**enc)
print(f"Inference time: {time.perf_counter() - t1:.3f}s")
