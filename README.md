# party and fête

party (PAge-wise Recognition of Text-y) is a line-level text recognizer that takes a full-page image and a line prompt. The prompt can be either a baseline (no bounding polygon required) or a bounding box, making it a drop-in replacement in most text recognition pipelines.

fête improves on party with a smaller architecture, faster inference, and higher recognition accuracy. Unless you have a specific reason to use the older party models, default to fête.

Both models are designed to tolerate slight inaccuracies in line segmentation, a common failure mode for line-level recognizers, while preserving visual grounding and traceability of predictions back to the page.

party and fête integrate with kraken through its plugin system.

## Installation

Install the latest stable release from PyPI:

```sh
pip install party-atr
```

Or install the latest development version from a git checkout:

```sh
pip install .
```

A compatible version of kraken (`~=7.3`) is installed automatically.

## Recognition

Download the pretrained fête base model with `kraken get` or from its [Zenodo record (DOI 10.5281/zenodo.24602222)](https://htrmopo.inria.fr/models/10.5281-zenodo.14616980/fete-multilingual-page-level-handwritten-and-printed-text-recognition-model):

```sh
kraken get 10.5281/zenodo.24602222
```

Run recognition on a party or fête `.safetensors` model with `kraken ocr`. The example below transcribes a pre-segmented PageXML or ALTO file and writes ALTO. kraken locates the page image from the reference in the input XML. If you downloaded the model with `kraken get`, use the model path it printed.

```sh
kraken -f xml -a -i in.xml out.xml ocr -m fete.safetensors
```

The base models are trained on both baseline and bounding box prompts. When a segmentation contains both, the recognizer prefers baseline prompts; pass `--linetype bbox` to `ocr` to use bounding-box prompts instead. The decoder also uses language metadata from the input segmentation, to prime the model with a language token for the line to be recognized. While useful for party to prevent switching between languages, evidence is currently limited for its utility with fête.

Pass model-specific options to `ocr` with `-O key=value`:

| Option | Models | Default | Effect |
| --- | --- | --- | --- |
| `add_lang_token` | party / fête | `true` | Set to `false` to ignore language metadata and let the autoregressive (AR) decoder predict the language. |
| `max_generated_tokens` | party / fête | `512` (party), `256` (fête) | Maximum number of tokens generated per line by the AR decoder. |
| `decoder_head` | fête | `ar` | Select `ar` for autoregressive decoding or `ctc` for CTC decoding. The CTC head typically trails the AR head by 2–3 percentage points in character accuracy. |
| `ctc_guard` | fête | `true` | Set to `false` to disable the CTC fallback for runaway AR output. |

Example:

```sh
kraken -f xml -a -i in.xml out.xml ocr -m fete.safetensors -O add_lang_token=false
```

Unlike party, fête is trained with an auxiliary CTC loss. This not only aids training, it also guards against runaway autoregressive generation at inference time by substituting the CTC prediction when the two outputs differ substantially in length. By default, if an AR transcription exceeds twice the length of the CTC transcription plus 10 characters, the CTC transcription is used instead.

## Fine-tuning and evaluation

Fine-tuning party and fête on new material works through `ketos`, just like standard kraken models.

First, compile PageXML or ALTO files containing line transcriptions and baselines into binary Arrow datasets. Include line boundaries if you plan to train with bounding-box prompts so the compiler can derive bounding boxes:

```sh
party compile -o train.arrow train/*.xml
party compile -o val.arrow val/*.xml
```

The compiler reads language tags from line-level XML metadata and assigns `und` to untagged lines. Use the global `--workers` option to compile pages in parallel and `--max-side` to cap the longest page edge:

```sh
party --workers 4 compile --max-side 2560 -o train.arrow train/*.xml
```

Create manifest files listing the `.arrow` shards to train and validate on:

```sh
ls train.arrow > train.lst
ls val.arrow > val.lst
```

Pass the manifests and a pretrained fête weights file to `ketos train`. Training samples both baseline and bounding-box prompts by default:

```sh
ketos train -f binary -i fete.safetensors -t train.lst -e val.lst
```

You can restrict fine-tuning and validation to a single prompt type. Because generalizing across both prompt types usually carries a small accuracy penalty, training with a single prompt type is recommended when targeting a fixed pipeline:

```sh
# Baseline prompts
ketos train -f binary -i fete.safetensors -t train.lst -e val.lst -O prompt_mode=curves

# Bounding-box prompts
ketos train -f binary -i fete.safetensors -t train.lst -e val.lst -O prompt_mode=boxes
```

When fine-tuning fête on data that contains characters outside the model's codec, add `--resize union`. This expands both the AR token embeddings/prototypes and the CTC head, randomly initializing the new weights to be learned during fine-tuning.

> **Note:** Training from scratch requires a large dataset and substantial compute; for most use cases, fine-tune the pretrained weights above.

If you want to train a new fête (or party) model from scratch without pretrained weights, select the architecture explicitly with `--arch fete` (or `--arch party`):

```sh
ketos train -f binary --arch fete -t train.lst -e val.lst
```

Resume an interrupted training run as with standard kraken models:

```sh
ketos train --resume checkpoint.ckpt
```

Training automatically exports the best checkpoint as `.safetensors`. To convert an intermediate checkpoint, use `ketos convert`. Evaluate weights on a compiled test set with `ketos test`:

```sh
ketos convert -o model.safetensors checkpoint.ckpt
ketos test -f binary -m model.safetensors test.arrow
```

## Changes with fête

fête improves efficiency over party with a smaller encoder and decoder and a reader module that extracts fixed-length per-line frame representations from the shared page feature map, so the autoregressive decoder attends to line frames rather than the full page at every step.

In addition, fête replaces party's linear output projection over a byte-level vocabulary with a cosine-similarity prototype head over Unicode code-point labels. At each step, the autoregressive decoder compares its hidden state against a learned prototype for each token to select the next token.

This design is intended to support glyph outlier detection and few-shot adaptation for new labels: instead of updating the network weights, prototypes can be added or updated by passing a few transcribed lines through the model. This capability is still experimental while we determine the best adaptation regime; code for gradient-free and hybrid adaptation will be released once it stabilizes.

## Original party model

The original party architecture remains supported. Download the [party v4 weights (DOI 10.5281/zenodo.20642057)](https://doi.org/10.5281/zenodo.20642057):

```sh
kraken get 10.5281/zenodo.20642057
```

Pass the model path printed by `kraken get` to the recognition, fine-tuning,
and evaluation commands above (omitting fête-only options such as
`decoder_head`, `ctc_guard`, and `--resize`).
