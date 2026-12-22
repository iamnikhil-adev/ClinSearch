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

for threads in [4, 8, 10]:
    torch.set_num_threads(threads)
    enc = tok(texts[:16], padding=True, truncation=True, max_length=512, return_tensors="pt")
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = model(**enc)
    print(
        f"Threads {threads}, batch 16: {time.perf_counter() - t0:.2f}s ({(time.perf_counter() - t0) / 16:.3f}s/doc)"
    )
