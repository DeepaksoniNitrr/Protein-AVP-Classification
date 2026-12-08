# Protein-AVP-Classification

## Sonified Protein AVP Classification Using Signal Processing and Deep Learning

This repository contains the implementation codes associated with the study:

**Attention-Based Deep Learning for Sonified Protein AVP Classification**

**Authors:** Deepak Kumar Soni, Dr. Deepak Singh, Meetesh Nevendra

The study investigates antiviral peptide classification using signal-processing-based representations of protein sequences and deep-learning models.

## Dataset Preparation and Sonification

The `dataset_preparation/fasta_to_protein_music/` directory contains five Jupyter notebooks implementing the conversion of protein sequences from the combined ENNAVIA FASTA collection into WAV audio files.

The combined FASTA collection contains records from ENNAVIA-A, ENNAVIA-B, ENNAVIA-C, and ENNAVIA-D. Audio files were generated from this combined collection and subsequently organized according to their ENNAVIA subset and class labels for the downstream experiments.

Five sonification strategies are included:

1. Direct amino-acid mapping
2. Rhythm and dynamics mapping
3. Hydrophobicity-based mapping
4. Molecular-mass-based mapping
5. Isoelectric-point (pI)-based mapping

Each notebook contains the corresponding amino-acid mapping and audio-generation implementation. The audio-generation code uses a sampling rate of 44.1 kHz. Further details of the mapping tables and signal-generation settings are provided in the directory README.

## Main Classification Models

Four experimental configurations were developed and evaluated using the ENNAVIA datasets:

| Dataset | Model | Spectrogram representation |
|---|---|---|
| ENNAVIA-A | InceptionV3 | Rhythm and dynamics mapping |
| ENNAVIA-B | InceptionV3 with squeeze-and-excitation (SE) attention | pI-based mapping |
| ENNAVIA-C | ResNet50 with convolutional block attention module (CBAM) | Molecular-mass mapping |
| ENNAVIA-D | ResNet50 with convolutional block attention module (CBAM) | Molecular-mass mapping |

The main implementation files contain the Python code used for the corresponding dataset experiments, including representation processing, model development, training, and evaluation.

## Supplementary Analyses

### Grad-CAM Interpretability Analysis

The `interpretability/` directory contains the Grad-CAM analysis for the ENNAVIA-B classifier based on pI-mapped spectrograms and the InceptionV3-SE model.

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to obtain class-specific localization maps from convolutional feature representations. The resulting heatmaps can be overlaid on input spectrograms to visualize regions contributing to the model's class predictions.

### Random-Mapping Control Experiment

The `random_mapping_control/` directory contains the ENNAVIA-B control experiment using randomly assigned amino-acid-to-frequency mappings and the InceptionV3-SE architecture.

The archived experiment uses a stratified image-level split of 70% training, 15% validation, and 15% testing, with random state 42. The test set contains 177 images: 87 antiviral and 90 negative samples.

The archived notebook reports the following test results:

| Metric | Result |
|---|---:|
| Accuracy | 76.84% |
| Precision | 83.82% |
| Recall | 65.52% |
| F1-score | 73.55% |
| Matthews correlation coefficient (MCC) | 0.5478 |
| ROC-AUC | 0.8577 |

This is a single control run. Its image-level split differs from the fixed peptide-level partitioning used in the main evaluation; the result is therefore reported as a separate control experiment rather than a paired estimate of the mapping effect.

## Repository Structure

```text
Protein-AVP-Classification/
├── dataset_preparation/
│   └── fasta_to_protein_music/
│       ├── Direct_Amino_Acid_Mapping.ipynb
│       ├── Rhythm_and_Dynamics_Mapping.ipynb
│       ├── Hydrophobicity_Based_Mapping.ipynb
│       ├── Molecular_Mass_Based_Mapping.ipynb
│       ├── Isoelectric_Point_Based_Mapping.ipynb
│       └── README.md
├── interpretability/
│   ├── GradCAM_ENNAVIA_B_pI_InceptionV3_SE.ipynb
│   └── README.md
├── random_mapping_control/
│   ├── Random_Mapping_Control_ENNAVIA_B_InceptionV3_SE.ipynb
│   └── README.md
├── ENNAVIA_A.py.txt
├── ENNAVIA_B.py.txt
├── ENNAVIA_C.py.txt
├── ENNAVIA_D.py.txt
├── requirements.txt
└── README.md
```

## Requirements

The dependencies used by the dataset-preparation notebooks include Biopython, NumPy, SoundFile, SciPy, Matplotlib, and librosa. The supplementary analysis dependencies are listed in `requirements.txt`.

## References

The ENNAVIA benchmark dataset is described in the associated research work. Please refer to the manuscript for dataset details, experimental protocols, and model evaluation.
