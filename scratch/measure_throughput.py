import json
import time
import torch
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
model = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder")
model.eval()

with open("data/beir/scifact/corpus.jsonl", encoding="utf-8") as f:
    lines = [json.loads(line) for _, line in zip(range(160), f)]
texts = [f"{l['title']}\n\n{l['text']}" for l in lines]

print("Torch threads:", torch.get_num_threads())
t0 = time.perf_counter()
for i in range(5):
    batch = texts[i * 32 : (i + 1) * 32]
    enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        _ = model(**enc)
    t_batch = time.perf_counter() - t0
    print(
        f"Batch {i + 1}/5 done. Cumulative docs: {(i + 1) * 32} in {t_batch:.2f}s ({((i + 1) * 32) / t_batch:.2f} docs/sec)"
    )

total_time = time.perf_counter() - t0
throughput = 160 / total_time
print(f"Final 5-batch throughput: {throughput:.2f} docs/sec (Total: {total_time:.2f}s)")
