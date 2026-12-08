# Grad-CAM — ENNAVIA-B pI-based Spectrograms

Run `GradCAM_ENNAVIA_B_pI_InceptionV3_SE.ipynb` after configuring the trained InceptionV3+SE checkpoint and the antiviral / random-sequence non-antiviral test-image directories. The notebook uses RGB loading and InceptionV3 `preprocess_input`, predicts class 1 as antiviral, and targets the predicted class when computing Grad-CAM. It saves per-image panels and `gradcam_predictions.csv` under `results/` (change `OUTPUT_DIR` if needed).

The uploaded source notebook contained conflicting preprocessing and label conventions and stale appended evaluation cells. This clean version removes those cells. Its figures have not been regenerated in this packaging step; rerun it before using the new outputs. Grad-CAM is qualitative and does not prove biological mechanisms.
