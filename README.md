# party and fête

party (PAge-wise Recognition of Text-y) is a line-wise text recognizer using
the full page image and a line prompt. The prompt can be either a baseline
(without a bounding polygon) or a bounding box, making it a drop-in replacement
in most text recognition pipelines.

fête iterates on party with a smaller model architecture, faster inference, and
better recognition accuracy. If you don't have a particular reason to use the
older party models, you should probably default to fête.

Both models are intended to be robust against slight inaccuracies in the
line segmentation, a common issue for line-wise recognizers, while retaining
their visual grounding and traceability of predictions on the written page.

party and fête are integrated into kraken through its plugin system.

## Installation

Install from a checkout of the git repository for the latest development version:

```sh
pip install .
```

or directly from PyPI for the latest stable release:

```sh
pip install party-atr
```

A version of kraken compatible with party will be installed automatically.

## Recognition

Download the pretrained fête base model with `kraken get` or from its Zenodo
record. [DOI 10.5281/zenodo.24602222](https://doi.org/10.5281/zenodo.24602222)

```sh
kraken get 10.5281/zenodo.24602222
```

Use a party or fête safetensors model with `kraken ocr`. The example below
transcribes a pre-segmented PageXML or ALTO file and writes ALTO. kraken finds
the page image through the reference in the input XML. Use the model path
printed by `kraken get` if you downloaded the model with that command.

```sh
kraken -f xml -a -i in.xml out.xml ocr -m fete.safetensors
```

Recognition defaults to baseline prompt; use `--linetype bbox` on `ocr` to use
bounding box prompts instead. The decoder uses language metadata contained in
the provided segmentation, either defined on the page- or line-level.

With kraken 7.3 or later, pass model-specific options to `ocr` as
`-O key=value`:

| Option | Models | Default | Effect |
| --- | --- | --- | --- |
| `add_lang_token` | party / fête | `true` | Set to `false` to disable language prompts from line or page metadata and let the AR decoder predict the language. |
| `max_generated_tokens` | party / fête | `512` for party, `256` for fête | Set the per-line AR decoding budget. |
| `decoder_head` | fête | `ar` | Use `ar` for autoregressive decoding or `ctc` for CTC decoding. The CTC head will usually lag the `AR` head by 2-3pp. |
| `ctc_guard` | fête | `true` | Set to `false` to disable the CTC fallback for runaway AR output. |

Example:

```sh
kraken -f xml -a -i in.xml out.xml ocr -m fete.safetensors -O add_lang_token=False
```

A peculiarity of fête is that the model is trained with a CTC auxiliary loss.
This does not only aid in training but can also be used at runtime to guard
against runaway generation by the autoregressive head by substituting its
prediction if the length between the two differs substantially. By default,
this guard is enabled; if an AR transcription exceeds twice the length of the
CTC transcription + 10 labels, the CTC transcription is used instead.

## Fine-tune and evaluate

Fine-tuning party / fête on new material is very similar to adapting a standard
kraken model in that it is integrated in ketos.

Compile PageXML or ALTO files with line transcriptions and baselines into
binary dataset files. Include line boundaries when training with box prompts
so the compiler can derive bounding boxes.

```sh
party compile -o train.arrow train/*.xml
party compile -o val.arrow val/*.xml
```

The compiler takes language tags from line-level XML metadata and uses `und`
for untagged lines. Use the global `--workers` option to compile pages in
parallel and `--max-side` to limit the longest page edge.

Training takes manifest files that list all the arrow shards that you want to train on:

```sh
ls train.arrow > train.lst
ls val.arrow > val.lst
```

Pass the manifests and a fête weights file to `ketos train`. Training samples
both baseline and box prompts by default.

```sh
ketos train -f binary -i fete.safetensors -t train.lst -e val.lst
```

It is possible to limit the prompt type to baselines or bounding boxes during
fine-tuning and validation. Generalization across types usually comes with a
small accuracy penalty so a fine-tuned model that is to be utilized in a specific
pipeline configuration should be trained with a single prompt type:

```sh
# Baseline prompts
ketos train -f binary -i fete.safetensors -t train.lst -e val.lst -O prompt_mode=curves

# Bounding-box prompts
ketos train -f binary -i fete.safetensors -t train.lst -e val.lst -O prompt_mode=boxes
```

Add `--resize union` if your training data contains characters outside the
model's codec. This expands both heads. The new CTC weights are initialized
randomly and learned through the auxiliary CTC loss during fine-tuning.

**Do not do this if you don't know what you're doing!** If you want to train a
new fête or party model from scratch without the existing weights, select the
architecture explicitly with `--arch fete`:

```sh
ketos train -f binary --arch fete -t train.lst -e val.lst
```

You can resume an interrupted training run as with standard kraken models:

```sh
ketos train --resume checkpoint.ckpt
```

Training exports the best checkpoint as safetensors. If you want to convert an
intermediate checkpoint, use `ketos convert`. `ketos test` works as usual to
evaluate weights on a compiled test set.

```sh
ketos convert -o model.safetensors checkpoint.ckpt
ketos test -f binary -m model.safetensors test.arrow
```

## Changes with fête

Apart from making party more efficient through sampling from the whole page
feature map, fête replaces party's linear output projection over a byte-based
vocabulary with a metric head over Unicode code-point labels. For each
prediction, the autoregressive decoder compares its hidden state with a learned
prototype for each token, computing the cosine similarity to select the next
token. 

This approach is intended to allow graph outlier detection and few-shot
adaptation for new labels. Instead of changing the weights, the prototype map
can be repartitioned by simply feeding a few transcribed lines through the
network. This is still experimental and we haven't figured out the optimal
fine-tuning regime yet. Code for total or partial gradient-free optimization
will be released once that's done.

## Original party model

The original party architecture is still supported. [Download the Party v4 weights](https://doi.org/10.5281/zenodo.20642057).

```sh
kraken get 10.5281/zenodo.20642057
```

Use the model path printed by `kraken get` with the same recognition,
fine-tuning, and evaluation commands above to keep using the original
architecture.
