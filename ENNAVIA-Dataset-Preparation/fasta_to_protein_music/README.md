# FASTA-to-Audio Conversion

This directory contains the five sonification implementations used to convert protein sequences from the combined ENNAVIA FASTA dataset into WAV audio files.

The combined FASTA input contained sequences from ENNAVIA-A, ENNAVIA-B, ENNAVIA-C, and ENNAVIA-D. Audio generation was performed on this combined sequence collection. The generated audio files were subsequently organized according to the dataset and class labels for the later experiments.

## Sonification methods

| Notebook | Mapping strategy | Implementation |
|---|---|---|
| `Direct_Amino_Acid_Mapping.ipynb` | Direct amino-acid mapping | Assigns a predefined musical frequency to each of the 20 standard amino acids. Each residue is represented by a 0.1-second sinusoidal tone at a sampling rate of 44.1 kHz and amplitude 0.5. The notebook also contains a Mel-spectrogram generation section. |
| `Rhythm_and_Dynamics_Mapping.ipynb` | Rhythm and dynamics mapping | Uses amino-acid-specific frequency, note duration, and amplitude lookup tables. The duration and amplitude values vary between 0.1 and 1.0 in the supplied mappings. |
| `Hydrophobicity_Based_Mapping.ipynb` | Hydrophobicity-based mapping | Uses a predefined amino-acid-to-frequency lookup table labelled for hydrophobicity-based sonification. Each residue is represented by a sinusoidal tone with a duration of 0.1 seconds at 44.1 kHz. |
| `Molecular_Mass_Based_Mapping.ipynb` | Molecular-mass-based mapping | Uses a predefined amino-acid-to-frequency lookup table associated with molecular-mass mapping. Each residue is represented by a 0.1-second tone at 44.1 kHz. |
| `Isoelectric_Point_Based_Mapping.ipynb` | Isoelectric-point-based mapping | Uses a predefined amino-acid-to-frequency lookup table associated with pI mapping. Each residue is represented by a 0.1-second tone at 44.1 kHz. |

The frequency lookup tables are defined in the corresponding notebooks and are part of the implemented sonification procedures.

## Input and output

- **Input:** Combined ENNAVIA FASTA file containing records from ENNAVIA-A, ENNAVIA-B, ENNAVIA-C, and ENNAVIA-D.
- **Output:** One WAV file per FASTA record, named using the corresponding record identifier after filename sanitization.
- **Sampling rate:** 44,100 Hz in the audio-generation implementations.

The notebooks contain local file paths from the original development environment. Set the FASTA input path and output directory to the locations used in the environment where the notebooks are executed.

## Dependencies

The notebooks use the following Python packages:

- Biopython
- NumPy
- SoundFile
- SciPy
- Matplotlib
- librosa

Install the packages with:

```bash
pip install biopython numpy soundfile scipy matplotlib librosa
```

## Processing sequence

1. Read protein records from the combined ENNAVIA FASTA file using Biopython.
2. Apply the selected amino-acid sonification mapping.
3. Generate the corresponding audio waveform.
4. Save the waveform as a WAV file using the FASTA record identifier.
5. Organize the generated audio files by ENNAVIA subset and class for subsequent feature-image generation and classification experiments.
