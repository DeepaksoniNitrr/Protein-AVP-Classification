# Grad-CAM: ENNAVIA-B pI-based spectrograms

This notebook applies Grad-CAM to the InceptionV3+SE classifier trained on ENNAVIA-B pI-based spectrograms. It visualizes the convolutional feature response associated with the model-predicted class and saves the input spectrogram, heatmap, and overlay.

The classifier output is interpreted as the probability of the positive class: antiviral (label 1). Random-sequence non-antiviral peptides form the negative class (label 0). Inputs are resized to 299 × 299 and preprocessed using the InceptionV3 `preprocess_input` function. The final InceptionV3 convolutional layer (`mixed10`) is used for Grad-CAM.

The analysis is qualitative and exploratory. The maps indicate image regions associated with model predictions and are not evidence of biological mechanisms.
