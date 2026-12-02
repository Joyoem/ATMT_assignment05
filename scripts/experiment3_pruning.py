import sys
import csv
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import sacrebleu

from seq2seq import models, utils
from seq2seq.data.dataset import Seq2SeqDataset

from seq2seq.decode import beam_search_decode

from seq2seq.decode_pruning import (
    beam_search_absolute,
    beam_search_max_candidates
)

torch.manual_seed(42)

assert torch.cuda.is_available()
device = torch.device("cuda")

OUT = Path("results/exp3")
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

assert len(ds) == 10000

MAX_SRC = model.encoder.pos_embed.size(1)
MAX_OUT = min(100, model.decoder.pos_embed.size(1))
BEAM_SIZE = 5

methods = {
    "no_pruning": beam_search_decode,
    "absolute_ap2.5": beam_search_absolute,
    "max_candidates_mc3": beam_search_max_candidates
}

config = {
    "checkpoint": str(Path("checkpoint.pt").resolve()),
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "sentences": len(ds),
    "beam_size": BEAM_SIZE,
    "batch_size": 1,
    "alpha": 0,
    "absolute_threshold": 2.5,
    "max_candidates_per_node": 3,
    "max_source_length": MAX_SRC,
    "max_generation_steps": MAX_OUT,
    "seed": 42
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print(json.dumps(config, indent=2), flush=True)


def clean_ids(ids):
    ids = list(ids)

    if ids and ids[0] == tgt.bos_id():
        ids = ids[1:]

    if tgt.eos_id() in ids:
        ids = ids[:ids.index(tgt.eos_id())]

    return [i for i in ids if i != tgt.pad_id()]


samples = []
references = []

# Prepare the identical inputs for every method.
for index in range(len(ds)):

    item = ds[index]
    tokens = item["source"]

    if tokens.numel() > MAX_SRC:
        tokens = tokens[:MAX_SRC].clone()
        tokens[-1] = src.eos_id()

    x = tokens.unsqueeze(0).to(device)
    mask = (x == src.pad_id()).view(1, 1, 1, -1)

    samples.append((x, mask))

    references.append(
        tgt.decode(clean_ids(item["target"].tolist()))
    )

(OUT / "references.txt").write_text(
    "\n".join(references) + "\n",
    encoding="utf-8"
)


def generate(fn, sample):

    x, mask = sample

    return fn(
        model=model,
        src_tokens=x,
        src_pad_mask=mask,
        max_out_len=MAX_OUT,
        tgt_tokenizer=tgt,
        args=args,
        device=device,
        beam_size=BEAM_SIZE,
        alpha=0.0
    )[0]


# Recheck the baseline against Experiment 1.
exp1_config = json.loads(
    Path("results/exp1/config.json").read_text()
)

exp1_predictions = json.loads(
    Path("results/exp1/optimized_k5.json").read_text()
)

with torch.inference_mode():

    for index, expected in zip(
        exp1_config["sample_indices"],
        exp1_predictions
    ):
        actual = generate(
            beam_search_decode, samples[index]
        )
        assert actual == expected

    print("BASELINE CONSISTENCY CHECK: OK", flush=True)

    # Smoke test for each pruning method.
    for name, fn in methods.items():

        for sample in samples[:3]:
            ids = generate(fn, sample)

            assert isinstance(ids, list)
            assert len(ids) > 1

        print(f"SMOKE TEST {name}: OK", flush=True)


rows = []
baseline_seconds = None
baseline_bleu = None
baseline_predictions = None

with torch.inference_mode():

    for name, fn in methods.items():

        print(f"START: {name}", flush=True)

        # Warmup is excluded from timing.
        for sample in samples[:3]:
            generate(fn, sample)

        predictions = []

        torch.cuda.synchronize()
        start = time.perf_counter()

        for i, sample in enumerate(samples):

            ids = generate(fn, sample)
            predictions.append(ids)

            if (i + 1) % 500 == 0:
                print(
                    f"{name}: {i+1}/{len(samples)}",
                    flush=True
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        # Detokenization and BLEU are outside the timer.
        translations = [
            tgt.decode(clean_ids(ids))
            for ids in predictions
        ]

        assert len(translations) == len(references)

        bleu_metric = sacrebleu.metrics.BLEU()
        bleu = bleu_metric.corpus_score(
            translations, [references]
        ).score

        if baseline_seconds is None:
            baseline_seconds = elapsed
            baseline_bleu = bleu
            baseline_predictions = predictions

        changed = sum(
            a != b
            for a, b in zip(
                predictions, baseline_predictions
            )
        )

        row = {
            "method": name,
            "sentences": len(translations),
            "beam_size": BEAM_SIZE,
            "alpha": 0,
            "BLEU": bleu,
            "delta_BLEU": bleu - baseline_bleu,
            "seconds": elapsed,
            "speedup": baseline_seconds / elapsed,
            "time_reduction_pct": (
                100 * (1 - elapsed / baseline_seconds)
            ),
            "changed_outputs": changed,
            "finished_with_eos": sum(
                ids[-1] == tgt.eos_id()
                for ids in predictions
            ),
            "avg_output_words": (
                sum(len(t.split()) for t in translations)
                / len(translations)
            ),
            "bleu_signature": str(
                bleu_metric.get_signature()
            )
        }

        rows.append(row)

        (OUT / f"{name}.translations.txt").write_text(
            "\n".join(translations) + "\n",
            encoding="utf-8"
        )

        (OUT / f"{name}.metrics.json").write_text(
            json.dumps(row, indent=2)
        )

        with (OUT / "pruning.csv").open("w") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

        print("RESULT:", json.dumps(row), flush=True)

print("EXPERIMENT 3 COMPLETE", flush=True)
