# Seeing Through the Clutter

Zoya Khan, Zehra Talat, Maryam Zafar, Mohid Ali
Advanced Topics in Machine Learning, Group 16, 2026

Vision-language models get worse at simple questions when the image also has clutter in it: look-alike objects,
misleading text, random objects. We built four VQA datasets where every scene comes in a clean version and several
cluttered ones, with the target objects pixel-identical in all of them, and used them to ask three questions:

1. How much does each kind of clutter hurt accuracy?
2. Does the clutter leak into the model's representation of image regions it never touched, and does that leak cause
   the wrong answers?
3. Can a sparse autoencoder trained on clean and cluttered pairs remove the leak inside the model and win the accuracy
   back?

## What's here

- `datasets/` the dataset generators, the validator and the scorer that defines accuracy
- `accuracy_drop/` question 1: answers of several VLMs on every image, and the analysis
- `entanglement/` question 2: leak, probes and activation patching on Qwen3-VL-4B and 8B
- `disentanglement/` question 3: the partitioned sparse autoencoder and its baselines on Qwen3-VL-4B and Gemma 4 E4B.
  `RULES.md` holds the decision rules, fixed before the test was run
- `disentanglement_qwen8b/` question 3 on Qwen3-VL-8B, written from scratch as an independent check (see its README)

The result tables are in each folder's `stats/`.

## Setup

Python 3.11, then `pip install -r requirements.txt`.

## Datasets

| Dataset | Task | Images |
|---|---|---|
| Shapes-VQA | count circles, triangles, squares and stars | 2,000 |
| Shapes-VQA Hard | count the shapes of one colour | 5,000 |
| Objects-VQA | count apples, cats, dogs and cars | 2,500 |
| Lines-VQA | follow a line from a dot to a numbered box | 3,000 |

Each has 500 scenes (512 x 512), split by scene into 350 train, 75 validation and 75 test. They live in the private
Hugging Face organisation `atml-shapes-vqa`, and can be rebuilt exactly:

```bash
python datasets/generate_dataset.py --overwrite
python datasets/generate_hard_dataset.py --overwrite
python datasets/generate_objects_dataset.py --overwrite
python datasets/generate_lines_dataset.py --overwrite
python datasets/validate_dataset.py --data data/objects_vqa
python datasets/vqa_scoring.py --predictions preds.csv --split test
```

## Running

The model runs were done on Kaggle with two T4 GPUs. Question 1 runs one model at a time:

```bash
python accuracy_drop/run_predictions.py --model qwen3vl4b --split all --out preds
python accuracy_drop/run_nameability.py --model qwen3vl4b --out preds
python accuracy_drop/analysis.py --model qwen3vl4b --preds preds --out results
```

For questions 2 and 3, `entanglement/kaggle/run.py` and `disentanglement/kaggle/run.py` clone this repo at a pinned
commit and run one `MODE` (and `MODEL` for question 3). The downloaded results are then analysed locally, for example:

```bash
export PYTHONPATH=entanglement/src:datasets:disentanglement/src
python -m tangle.analysis.effects runs/full4b/results --model qwen4b --dataset objects
python -m untangle.analysis.test runs/test/results --ceiling runs/ceiling/results
```

The Hugging Face datasets are private, so the runs need an `HF_TOKEN` with access to them.

The code was developed in [Mohidali2005/seeing-through-the-clutter](https://github.com/Mohidali2005/seeing-through-the-clutter),
[zoyakhan51/clutter-vlm](https://github.com/zoyakhan51/clutter-vlm),
[zoyakhan51/seeing-through-the-clutter](https://github.com/zoyakhan51/seeing-through-the-clutter/tree/gemma-part2) and
[MaryammZafarr/untangle-qwen8b](https://github.com/MaryammZafarr/untangle-qwen8b); commit hashes in `RULES.md`
refer to those.
