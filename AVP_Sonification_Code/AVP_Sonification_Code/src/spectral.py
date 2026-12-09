"""Audio -> spectral feature matrix -> bare PNG image.

Three representations (Supplementary Table S3):

    spectrogram   mel spectrogram, 128 mel bands, upper limit 8 kHz, power in dB
    chromagram    STFT-based chromagram (12 pitch classes)
    mfcc          13 mel-frequency cepstral coefficients

Axes, tick marks, labels, margins and colour bars are removed, so the exported PNG contains
only spectral information, as described in the manuscript.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless; must be set before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPRESENTATIONS = ("spectrogram", "chromagram", "mfcc")


def feature_matrix(
    signal: np.ndarray,
    sample_rate: int,
    representation: str,
    config: dict,
) -> np.ndarray:
    """Compute the 2-D feature matrix of one waveform.

    Returns an array shaped (n_bands, n_frames). Spectrogram values are in dB relative to the
    per-image maximum; chromagram and MFCC values are returned on their native scale.
    """
    import librosa

    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}; expected {REPRESENTATIONS}")

    signal = np.asarray(signal, dtype=np.float32)
    n_fft = int(config.get("n_fft", 2048))
    hop_length = int(config.get("hop_length", 512))
    window = str(config.get("window", "hann"))

    # A peptide can be shorter than one analysis window; shrink n_fft instead of failing.
    if signal.size < n_fft:
        n_fft = max(256, 2 ** int(np.floor(np.log2(max(signal.size, 256)))))
        hop_length = max(64, n_fft // 4)

    if representation == "spectrogram":
        mel = librosa.feature.melspectrogram(
            y=signal,
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            n_mels=int(config.get("n_mels", 128)),
            fmax=float(config.get("fmax", 8000)),
            power=2.0,
        )
        return librosa.power_to_db(mel, ref=np.max)

    if representation == "chromagram":
        return librosa.feature.chroma_stft(
            y=signal,
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
        )

    return librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=int(config.get("n_mfcc", 13)),
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
    )


def save_image(matrix: np.ndarray, path: str | Path, config: dict) -> Path:
    """Render a feature matrix as a square PNG with no axes, labels, margins or colour bar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    size = int(config.get("image_size", 299))
    dpi = int(config.get("dpi", 100))
    cmap = str(config.get("cmap", "magma"))

    fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
    try:
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))  # fills the canvas: no margins
        ax.set_axis_off()
        ax.imshow(
            np.asarray(matrix, dtype=np.float32),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
        )
        # figsize == size/dpi and an axes filling [0, 0, 1, 1] give exactly size x size px.
        fig.savefig(path, dpi=dpi)
    finally:
        plt.close(fig)
    return path


def signal_to_image(
    signal: np.ndarray,
    sample_rate: int,
    path: str | Path,
    representation: str,
    config: dict,
) -> Path:
    """Feature extraction plus PNG export in one call."""
    matrix = feature_matrix(signal, sample_rate, representation, config)
    return save_image(matrix, path, config)
