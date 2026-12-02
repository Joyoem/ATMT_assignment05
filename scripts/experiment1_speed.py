import sys
import csv
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from seq2seq import models, utils
from seq2seq.data.dataset import Seq2SeqDataset
from seq2seq import decode_original as original
from seq2seq import decode as optimized

torch.manual_seed(42)

assert torch.cuda.is_available()
device = torch.device("cuda")

OUT = Path("results/exp1")
OUT.mkdir(parents=True, exist_ok=True)

DATA = Path("course_data")
CHECKPOINT = Path("checkpoint.pt")

src_path = str(DATA / "tokenizers/cz-bpe-8000.model")
tgt_path = str(DATA / "tokenizers/en-bpe-8000.model")

src = utils.load_tokenizer(src_path)
tgt = utils.load_tokenizer(tgt_path)

# Load the Assignment 3 model.
ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

args = ckpt["args"]
args.cuda = True

model = models.build_model(args, src, tgt).to(device)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()

print("CHECKPOINT LOAD: OK", flush=True)
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Parameters:", sum(p.numel() for p in model.parameters()))

del ckpt

# Keep the same data processing as Assignment 3.
ds = Seq2SeqDataset(
    str(DATA / "prepared/test.cz"),
    str(DATA / "prepared/test.en"),
    src_path,
    tgt_path
)

assert len(ds) == 10000

MAX_SRC = model.encoder.pos_embed.size(1)
MAX_OUT = min(100, model.decoder.pos_embed.size(1))
N = 80

indices = np.linspace(
    0, len(ds) - 1, N, dtype=int
).tolist()

metadata = {
    "checkpoint": str(CHECKPOINT.resolve()),
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "dataset_size": len(ds),
    "sample_size": N,
    "sample_indices": indices,
    "max_source_length": MAX_SRC,
    "max_generation_steps": MAX_OUT,
    "beam_sizes": [1, 3, 5],
    "batch_size": 1,
    "alpha": 0,
    "seed": 42
}

(OUT / "config.json").write_text(
    json.dumps(metadata, indent=2)
)

print(json.dumps(metadata, indent=2), flush=True)

# Prepare the same inputs for all conditions.
samples = []

for index in indices:
    tokens = ds[index]["source"]

    if tokens.numel() > MAX_SRC:
        tokens = tokens[:MAX_SRC].clone()
        tokens[-1] = src.eos_id()

    x = tokens.unsqueeze(0).to(device)
    mask = (x == src.pad_id()).view(1, 1, 1, -1)

    samples.append((x, mask))


def generate(module, sample, beam_size):
    x, mask = sample

    kwargs = dict(
        model=model,
        src_tokens=x,
        src_pad_mask=mask,
        max_out_len=MAX_OUT,
        tgt_tokenizer=tgt,
        args=args,
        device=device
    )

    if beam_size == 1:
        return module.decode(**kwargs)[0]

    return module.beam_search_decode(
        **kwargs,
        beam_size=beam_size,
        alpha=0.0
    )[0]


def detokenize(ids):
    ids = list(ids)

    if ids and ids[0] == tgt.bos_id():
        ids = ids[1:]

    if tgt.eos_id() in ids:
        ids = ids[:ids.index(tgt.eos_id())]

    ids = [i for i in ids if i != tgt.pad_id()]

    return tgt.decode(ids)


@torch.inference_mode()
def benchmark(module, beam_size):

    # GPU warmup, excluded from timing.
    for sample in samples[:3]:
        generate(module, sample, beam_size)

    torch.cuda.synchronize()

    start = time.perf_counter()

    predictions = [
        generate(module, sample, beam_size)
        for sample in samples
    ]

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed, predictions


# Smoke test before the full comparison.
with torch.inference_mode():
    for k in [1, 3, 5]:
        for sample in samples[:3]:
            a = generate(original, sample, k)
            b = generate(optimized, sample, k)

            assert a == b, (
                f"Smoke test mismatch: beam_size={k}"
            )

        print(f"SMOKE TEST k={k}: OK", flush=True)


# Experiment 1
rows = []

for k in [1, 3, 5]:

    t_old, p_old = benchmark(original, k)
    t_new, p_new = benchmark(optimized, k)

    matches = sum(
        a == b for a, b in zip(p_old, p_new)
    )

    row = {
        "beam_size": k,
        "sentences": N,
        "original_seconds": t_old,
        "optimized_seconds": t_new,
        "speedup": t_old / t_new,
        "time_reduction_pct": 100 * (1 - t_new / t_old),
        "identical_outputs": matches,
        "total_outputs": N
    }

    rows.append(row)

    for name, predictions in [
        ("original", p_old),
        ("optimized", p_new)
    ]:
        prefix = OUT / f"{name}_k{k}"

        prefix.with_suffix(".json").write_text(
            json.dumps(predictions)
        )

        prefix.with_suffix(".txt").write_text(
            "\n".join(
                detokenize(ids) for ids in predictions
            ) + "\n",
            encoding="utf-8"
        )

    print("RESULT:", json.dumps(row), flush=True)

    with (OUT / "speed.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    assert matches == N, (
        f"Output mismatch at beam_size={k}"
    )

print("EXPERIMENT 1 COMPLETE", flush=True)
