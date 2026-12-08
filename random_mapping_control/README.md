# Random-mapping control: ENNAVIA-B

This notebook evaluates one fixed random amino-acid-to-frequency assignment using InceptionV3+SE. It uses pre-generated random-mapping spectrogram images and the archived stratified 70:15:15 image-array split (random state 42). The resulting test set contains 177 images: 87 antiviral and 90 random-sequence non-antiviral.

The archived test metrics are accuracy 76.84%, precision 83.82%, recall 65.52%, F1-score 73.55%, MCC 0.5478 and ROC-AUC 0.8577. These values correspond to one assignment and one split. The result is descriptive, not a paired causal comparison with the five-seed pI evaluation. The notebook does not include peptide identifiers that verify identical test-peptide membership, nor does it generate the upstream random mapping and sonification images.
