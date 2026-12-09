#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Full pipeline, Linux / macOS. Put the ENNAVIA FASTA files in data/raw first
# (see data/README.md). No dataset ships with this package.
#
# The ablation step trains 180 models and takes hours on a GPU; comment it out
# if you only want the four selected configurations.
# ---------------------------------------------------------------------------
set -euo pipefail

PY="${PY:-python}"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

echo "=== 0/8  installation check (no dataset needed) ==="
"$PY" run.py selftest

echo
echo "=== 1/8  sequence-level 70:15:15 partition ==="
"$PY" run.py splits --subset all

echo
echo "=== 2/8  sonification: peptide -> WAV ==="
"$PY" run.py sonify --subset all

echo
echo "=== 3/8  spectral images: WAV -> PNG ==="
"$PY" run.py images --subset all --representation spectrogram

echo
echo "=== 4/8  leakage verification ==="
"$PY" run.py verify --subset all

echo
echo "=== 5/8  selected configuration per subset, five seeds ==="
"$PY" run.py train --subset A --model inceptionv3 --attention se
"$PY" run.py train --subset B --model inceptionv3 --attention se
"$PY" run.py train --subset C --model resnet50    --attention cbam
"$PY" run.py train --subset D --model resnet50    --attention cbam

echo
echo "=== 6/8  backbone and attention ablation: 9 configurations x 5 seeds x 4 subsets ==="
"$PY" run.py ablation --subset all --no-checkpoint

echo
echo "=== 7/8  random amino-acid-to-frequency mapping control (ENNAVIA-B) ==="
"$PY" run.py sonify  --subset B --mapping random --audio-dir data/audio_random
"$PY" run.py images  --subset B --mapping random --audio-dir data/audio_random --images-dir data/images_random
"$PY" run.py control --subset B

echo
echo "=== 8/8  tables and figures ==="
"$PY" run.py tables
"$PY" run.py figures --subset all
"$PY" run.py gradcam --subset B --seed 3407

echo
echo "All stages finished. Tables: results/tables   Figures: results/figures"
