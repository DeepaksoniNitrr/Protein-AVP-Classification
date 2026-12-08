
# Protein-AVP-Classification
Codes for Sonified Protein AVP Classification
# Sonified Protein
AVP Classification using Signal Processing and Deep Learning

This repository contains the implementation used in the paper:

Deepak Kumar Soni, Dr. Deepak Singh,Meetesh Nevendra  
Attention-Based Deep Learning for Sonified Protein
AVP Classification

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


Models:
- ENNAVIA A – InceptionV3 
- ENNAVIA B – InceptionV3 + SE Attention
- ENNAVIA C – ResNet50 + CBAM
- ENNAVIA D – ResNet50 + CBAM

  # Protein AVP Classification

This repository contains the implementation codes used in the study on viral protein classification using signal processing and deep learning techniques.

Four experimental models were developed and evaluated:

ENNAVIA A – InceptionV3 with spectrogram representations based on rhythm and dynamics mapping.

ENNAVIA B – InceptionV3 combined with SE attention mechanism using pI (isoelectric point) based spectrogram mapping.

ENNAVIA C – ResNet50 integrated with CBAM attention using molecular mass based spectrogram mapping.

ENNAVIA D – ResNet50 with CBAM attention using an alternative molecular mass based spectrogram configuration.

The provided code files contain the core Python implementation used for preprocessing, spectrogram generation, model training, and evaluation during experimentation.
.
## Supplementary Analyses

### 1. Grad-CAM Interpretability Analysis

The `interpretability/` directory contains the Grad-CAM analysis for the ENNAVIA-B classifier based on pI-mapped spectrograms and the InceptionV3-SE model.

The analysis uses Gradient-weighted Class Activation Mapping (Grad-CAM) to obtain class-specific localization maps from the convolutional feature representations. The resulting heatmaps can be overlaid on the input spectrograms to visualize regions that contribute to the model's class predictions.

The notebook includes model loading, input-image preprocessing, Grad-CAM computation, and visualization.

### 2. Random-Mapping Control Experiment

The `random_mapping_control/` directory contains the control experiment for ENNAVIA-B using randomly assigned amino-acid-to-frequency mappings and the InceptionV3-SE architecture.

The control experiment uses a stratified image-level split of 70% training, 15% validation, and 15% testing, with random state 42. The resulting test set contains 177 images: 87 antiviral and 90 negative samples.

The archived notebook reports the following test results:

| Metric | Result |
|---|---:|
| Accuracy | 76.84% |
| Precision | 83.82% |
| Recall | 65.52% |
| F1-score | 73.55% |
| Matthews correlation coefficient (MCC) | 0.5478 |
| ROC-AUC | 0.8577 |

This is a single control run. Its image-level split differs from the fixed peptide-level partitioning used in the main evaluation; therefore, the result is reported as a separate control experiment and is not a paired estimate of the effect of the mapping strategy.

## Repository Structure

```text
Protein-AVP-Classification/
├── ENNAVIA_A.py.txt
├── ENNAVIA_B.py.txt
├── ENNAVIA_C.py.txt
├── ENNAVIA_D.py.txt
├── interpretability/
│   ├── GradCAM_ENNAVIA_B_pI_InceptionV3_SE.ipynb
│   └── README.md
├── random_mapping_control/
│   ├── Random_Mapping_Control_ENNAVIA_B_InceptionV3_SE.ipynb
│   └── README.md
├── requirements.txt
└── README.md
```

## Requirements

The Python packages used by the supplementary notebooks are listed in `requirements.txt`.

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## Notes

- The main classification experiments and the supplementary analyses are documented separately because they use different experimental protocols.
- The random-mapping control metrics are the values recorded in the archived notebook output.
- Grad-CAM visualizations are generated by executing the notebook with the corresponding trained model checkpoint and input spectrograms.
