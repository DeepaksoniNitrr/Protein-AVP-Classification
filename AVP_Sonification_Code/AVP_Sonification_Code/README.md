# Sonification-Based Spectral Feature Learning with Attention-Based Deep Neural Networks for Antiviral Peptide Classification

Reference implementation of the pipeline described in the manuscript:

peptide FASTA → sequence-level partition → biologically informed **sonification** (WAV) →
**spectral images** (mel-spectrogram / chromagram / MFCC PNG) → **CNN / ResNet50 / InceptionV3**
with optional **SE** or **CBAM** attention → five-seed evaluation on fixed test partitions.

> **No dataset is included in this package.** Download the ENNAVIA benchmark yourself
> (<https://research.timmons.eu/ennavia-dataset/>) and place the FASTA files as described in
> [`data/README.md`](data/README.md).
>
> **No result values are hard-coded anywhere in this code.** Every number in the generated
> tables and figures comes from the runs you execute. Nothing is pre-filled, mocked or seeded
> with published values.

---

## 1. Install

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

PyTorch: `requirements.txt` installs the default (CPU or bundled-CUDA) wheel. For a specific CUDA
build, install torch/torchvision first from <https://pytorch.org/get-started/locally/>, then run
`pip install -r requirements.txt`.

Check the install without any dataset:

```bash
python run.py selftest
```

This runs the sonification, image generation, all nine model heads and the metric functions on a
handful of synthetic peptide strings. It proves the code executes; it produces **no** experimental
results.

## 2. Put the data in place

```
data/raw/ENNAVIA-A/positive.fasta     # AVP
data/raw/ENNAVIA-A/negative.fasta     # experimentally validated non-antiviral
data/raw/ENNAVIA-B/positive.fasta     # AVP
data/raw/ENNAVIA-B/negative.fasta     # random non-secretory
data/raw/ENNAVIA-C/positive.fasta     # anti-coronavirus
data/raw/ENNAVIA-C/negative.fasta     # experimentally validated non-antiviral
data/raw/ENNAVIA-D/positive.fasta     # anti-coronavirus
data/raw/ENNAVIA-D/negative.fasta     # random non-secretory
```

See [`data/README.md`](data/README.md) for details and accepted alternatives.

## 3. Run the pipeline

One subset at a time (`--subset A|B|C|D`), or `--subset all`.

```bash
# 1) sequence-level stratified 70:15:15 partition (NumPy RandomState, seed 42)
python run.py splits   --subset all

# 2) sonification -> mono 44.1 kHz WAV, one file per peptide
python run.py sonify   --subset all

# 3) spectral images -> PNG, written into the partition folder of each peptide
python run.py images   --subset all --representation spectrogram

# 4) leakage check: no peptide and no identical image in two partitions (MD5)
python run.py verify   --subset all

# 5) train + evaluate the configuration selected for the subset, five seeds
python run.py train    --subset A --model inceptionv3 --attention se
python run.py train    --subset B --model inceptionv3 --attention se
python run.py train    --subset C --model resnet50    --attention cbam
python run.py train    --subset D --model resnet50    --attention cbam

# 6) full ablation: 3 backbones x {none, se, cbam} x 5 seeds x 4 subsets = 180 runs
python run.py ablation --subset all

# 7) random amino-acid-to-frequency mapping control (ENNAVIA-B)
python run.py control  --subset B

# 8) tables and figures from whatever has been run
python run.py tables
python run.py figures  --subset all
python run.py gradcam  --subset B --model inceptionv3 --attention se --seed 3407
```

Convenience wrappers that run steps 1–7 in order:

```
RUN_ALL.bat      (Windows)
./run_all.sh     (Linux / macOS)
```

The default sonification mapping per subset follows the manuscript
(A: rhythm–dynamics, B: pI, C and D: molecular mass) and is set in
[`configs/default.yaml`](configs/default.yaml). Override with `--mapping`.

## 4. What lands where

```
data/raw/<SUBSET>/                     FASTA you provide (not in this package)
data/splits/<SUBSET>_partition.csv     peptide_id, label, split, sequence, md5 of sequence
data/audio/<SUBSET>/<split>/<label>/   <peptide_id>.wav
data/images/<SUBSET>/<split>/<label>/  <peptide_id>.png
results/<SUBSET>/<config>/seed<N>/     history.csv, metrics.json, predictions.csv, best.pt
results/tables/                        table2, table6, per-seed tables (CSV + LaTeX)
results/figures/                       roc_*.png, confusion_*.png, loss_*.png, gradcam_*.png
```

`predictions.csv` follows the per-peptide schema of the supplement:
`dataset, seed, peptide_id, y_true, y_score`.

## 5. Protocol implemented

| Item | Setting |
| --- | --- |
| Partition | stratified 70:15:15 at **peptide-sequence level, before sonification** |
| Partition RNG | `numpy.random.RandomState(42)`, per-class permutation |
| Audio | mono WAV, 44.1 kHz |
| Mel-spectrogram | 128 mel bands, `fmax` 8 kHz, axes/labels/margins/colorbar removed |
| MFCC | 13 cepstral coefficients |
| Chromagram | STFT-based (librosa) |
| Input image | 224 × 224 × 3, ImageNet channel statistics |
| Augmentation (train only) | horizontal flip p=0.5, vertical flip p=0.5, brightness ∈ [0.8, 1.2] |
| Optimizer | Adam, lr 1e-4, batch size 32 |
| LR schedule | × 0.9 every 10 000 optimization steps |
| Dropout | 0.5 |
| L2 | 0.01 on the 512-unit dense layer weight, **added to the loss** |
| Epochs | max 200, early stopping on validation loss, patience 25, best checkpoint restored |
| Fine-tuning | InceptionV3: `Mixed_7b`, `Mixed_7c` only · ResNet50: `layer4` only · custom CNN: from scratch |
| Attention | SE (r=16) or CBAM (r=8, 7×7 spatial) on the final 2048-channel map; on the custom CNN at the end of every conv block |
| Test | evaluated **once per run**, threshold 0.5; AUC from scores (average ranks for ties) |
| Seeds | 42, 123, 2024, 3407, 7777 |
| Aggregation | mean ± **sample** SD (divisor n−1) over the five seeds |

Undefined precision / MCC denominators are reported as 0, as in the supplement.

## 6. Reproducibility notes

- `torch.manual_seed`, `numpy.random.seed`, `random.seed`, deterministic cuDNN, seeded DataLoader
  generator and `worker_init_fn` are all set per run (`src/reproducibility.py`).
- The partitions are written once and reused by every model and every seed. Only layer
  initialization, mini-batch order and augmentation vary with the seed.
- `run.py verify` recomputes MD5 digests of sequences and of generated images and fails if any
  peptide or image appears in more than one partition.
- Exact per-class partition counts are taken from Table I of the manuscript
  (`src/data_splits.py: PARTITION_COUNTS`). If your FASTA files have different class sizes, the
  code falls back to a ratio-based split and prints a warning, so the discrepancy is visible.
- Sonification constants (frequency ranges, tone duration, envelope, crossfade, FM index, group
  durations and amplitudes) are collected in `configs/default.yaml` under `sonification`. The
  manuscript states the mapped properties and that lookup values were used unnormalized, but not
  every numeric constant; the values shipped here are this implementation's documented choice and
  are reported in full so a run can be repeated exactly.

## 7. Layout

```
run.py                  single CLI entry point for every stage
configs/default.yaml    all hyperparameters and sonification constants
src/amino_acids.py      hydrophobicity / mass / pI / group lookup tables
src/sonification.py     the five mappings + Eq. (2) synthesis, envelope, crossfade, anti-alias
src/spectral.py         STFT / mel-spectrogram / chromagram / MFCC -> bare PNG
src/data_splits.py      sequence-level stratified partition, FASTA parsing, leakage checks
src/datasets.py         image dataset, augmentation, deterministic loaders
src/attention.py        SE block, CBAM (channel + spatial)
src/models.py           custom CNN, ResNet50, InceptionV3 x {none, SE, CBAM}
src/metrics.py          Acc, Prec, Rec, F1, MCC, AUC, five-seed aggregation
src/train.py            one training run end to end
src/evaluate.py         single pass over the test partition, prediction records
src/gradcam.py          Grad-CAM on the attention-refined feature map
src/figures.py          ROC, confusion matrices, loss curves
src/tables.py           Table II / Table VI / per-seed tables (CSV + LaTeX)
src/control.py          random amino-acid-to-frequency mapping control
tests/test_pipeline.py  dataset-free smoke tests (pytest)
```

## 8. Citation

If you use this code, cite the manuscript: D. K. Soni, M. Nevendra, D. Singh, *Sonification-Based
Spectral Feature Learning with Attention-Based Deep Neural Networks for Antiviral Peptide
Classification*.
