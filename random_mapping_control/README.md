# Random-Mapping Control — ENNAVIA-B

Run `Random_Mapping_Control_ENNAVIA_B_InceptionV3_SE.ipynb` after configuring the four pre-generated image directories. The notebook preserves the archived InceptionV3+SE architecture, augmentation, training schedule, and image-array-level stratified 70:15:15 split (`random_state=42`).

Archived test metrics: accuracy 76.84%, precision 83.82%, recall 65.52%, F1-score 73.55%, MCC 0.5478, and ROC-AUC 0.8577. These are the saved outputs of the uploaded notebook, not newly regenerated outputs from this repository package.

Important: original train and test image directories are combined before the new split. This is not the fixed peptide-level, five-seed protocol used for the principal manuscript experiments. The random mapping assignment and image-generation pipeline are upstream inputs and are not included here.
