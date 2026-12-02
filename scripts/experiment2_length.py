import sys
import csv
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np

from seq2seq import models, utils
from seq2seq.data.dataset import Seq2SeqDataset
from seq2seq.decode_length import beam_search_decode

torch.manual_seed(42)

assert torch.cuda.is_available()
device = torch.device("cuda")

OUT = Path("results/exp2")
OUT.mkdir(parents=True, exist_ok=True)

DATA = Path("course_data")

src_path = str(DATA / "tokenizers/cz-bpe-8000.model")
tgt_path = str(DATA / "tokenizers/en-bpe-8000.model")

src = utils.load_tokenizer(src_path)
tgt = utils.load_tokenizer(tgt_path)

ckpt = torch.load(
    "checkpoint.pt",
    map_location="cpu",
    weights_only=False
)

args = ckpt["args"]
args.cuda = True

model = models.build_model(args, src, tgt).to(device)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()

del ckpt

ds = Seq2SeqDataset(
    str(DATA / "prepared/test.cz"),
    str(DATA / "prepared/test.en"),
    src_path,
    tgt_path
)

config = json.loads(
    Path("results/exp1/config.json").read_text()
)

indices = config["sample_indices"]

MAX_SRC = config["max_source_length"]
MAX_OUT = config["max_generation_steps"]

ALPHAS = [0.0, 0.5, 0.7, 1.0, 2.0]

def clean_ids(ids):
    ids = list(ids)

    if ids and ids[0] == tgt.bos_id():
        ids = ids[1:]

    if tgt.eos_id() in ids:
        ids = ids[:ids.index(tgt.eos_id())]

    return [i for i in ids if i != tgt.pad_id()]


samples = []
references = []

for index in indices:

    item = ds[index]
    tokens = item["source"]

    if tokens.numel() > MAX_SRC:
        tokens = tokens[:MAX_SRC].clone()
        tokens[-1] = src.eos_id()

    x = tokens.unsqueeze(0).to(device)
    mask = (x == src.pad_id()).view(1, 1, 1, -1)

    samples.append((x, mask))

    ref = tgt.decode(clean_ids(item["target"].tolist()))
    references.append(ref)


ref_length = float(np.mean([
    len(ref.split()) for ref in references
]))

old_predictions = json.loads(
    Path("results/exp1/optimized_k5.json").read_text()
)

rows = []

with torch.inference_mode():

    for alpha in ALPHAS:

        predictions = []

        torch.cuda.synchronize()
        start = time.perf_counter()

        for x, mask in samples:

            ids = beam_search_decode(
                model=model,
                src_tokens=x,
                src_pad_mask=mask,
                max_out_len=MAX_OUT,
                tgt_tokenizer=tgt,
                args=args,
                device=device,
                beam_size=5,
                alpha=alpha
            )[0]

            predictions.append(ids)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        # Verify that alpha=0 reproduces Experiment 1.
        if alpha == 0:
            assert predictions == old_predictions
            print("ALPHA 0 CHECK: OK", flush=True)

        cleaned = [clean_ids(ids) for ids in predictions]

        translations = [
            tgt.decode(ids) for ids in cleaned
        ]

        word_lengths = [
            len(text.split()) for text in translations
        ]

        token_lengths = [
            len(ids) for ids in cleaned
        ]

        row = {
            "alpha": alpha,
            "beam_size": 5,
            "sentences": len(indices),
            "avg_output_words": float(np.mean(word_lengths)),
            "avg_output_tokens": float(np.mean(token_lengths)),
            "avg_reference_words": ref_length,
            "length_ratio": float(
                np.mean(word_lengths) / ref_length
            ),
            "finished_with_eos": sum(
                ids[-1] == tgt.eos_id()
                for ids in predictions
            ),
            "seconds": elapsed
        }

        rows.append(row)

        (OUT / f"alpha_{alpha}.txt").write_text(
            "\n".join(translations) + "\n",
            encoding="utf-8"
        )

        (OUT / f"alpha_{alpha}.json").write_text(
            json.dumps(predictions)
        )

        with (OUT / "length.csv").open("w") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

        print("RESULT:", json.dumps(row), flush=True)

(OUT / "references.txt").write_text(
    "\n".join(references) + "\n",
    encoding="utf-8"
)

print("EXPERIMENT 2 COMPLETE", flush=True)
