"""Protein sonification: peptide sequence -> mono 44.1 kHz audio signal.

Implements Eq. (2) of the manuscript,

    X(t) = sum_i  A_i * g(t; D_i) * sin(2*pi*f_i*t + phi_i + tau_i)

for the five mapping schemes:

    direct           fixed frequency per amino acid
    hydrophobicity   Kyte-Doolittle hydropathy -> frequency (and amplitude)
    mass             residue molecular weight -> frequency
    pi               isoelectric point -> frequency
    rhythm           residue group -> duration and amplitude (temporal structure)

plus the `random` control used in Section IV-G, which replaces the direct frequency table by
one fixed randomly generated one-to-one assignment.

Property values are read from the fixed tables in `amino_acids.py` and converted into auditory
parameters by the constants in `configs/default.yaml`; nothing is normalized against the
dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .amino_acids import (
    ALPHABET,
    HYDROPHOBICITY,
    ISOELECTRIC_POINT,
    MOLECULAR_MASS,
    RESIDUE_GROUP,
    clean_sequence,
    direct_frequency_table,
    is_canonical,
)

MAPPINGS = ("direct", "hydrophobicity", "mass", "pi", "rhythm", "random")


@dataclass(frozen=True)
class ResidueTone:
    """Auditory parameters of a single residue."""

    frequency: float    # f_i   [Hz]
    amplitude: float    # A_i   [linear]
    duration: float     # D_i   [s]
    mod_index: float    # tau_i modulation index [rad]
    mod_frequency: float  # tau_i modulation rate [Hz]


class Sonifier:
    """Turns peptide sequences into waveforms under one mapping scheme."""

    def __init__(self, config: dict, mapping: str = "direct"):
        if mapping not in MAPPINGS:
            raise ValueError(f"unknown mapping {mapping!r}; expected one of {MAPPINGS}")
        self.mapping = mapping
        self.cfg = dict(config)

        self.sample_rate = int(self.cfg.get("sample_rate", 44100))
        self.base_duration = float(self.cfg.get("base_duration", 0.12))
        self.base_amplitude = float(self.cfg.get("base_amplitude", 0.80))
        self.crossfade = float(self.cfg.get("crossfade", 0.020))
        self.ramp_fraction = float(self.cfg.get("ramp_fraction", 0.25))
        self.peak = float(self.cfg.get("peak_normalization", 0.95))

        self.min_frequency = float(self.cfg.get("min_frequency", 20.0))
        self.max_frequency = float(self.cfg.get("max_frequency_fraction", 0.45)) * self.sample_rate

        self.group_duration = dict(self.cfg.get("rhythm_group_duration", {}))
        self.group_amplitude = dict(self.cfg.get("rhythm_group_amplitude", {}))
        self.timbre_index = dict(self.cfg.get("timbre_modulation_index", {}))
        self.timbre_frequency = dict(self.cfg.get("timbre_modulation_frequency", {}))

        self._direct = direct_frequency_table(
            base_frequency=float(self.cfg.get("direct_base_frequency", 220.0)),
            semitone_step=int(self.cfg.get("direct_semitone_step", 1)),
        )
        if mapping == "random":
            self._direct = random_frequency_table(
                self._direct, seed=int(self.cfg.get("random_mapping_seed", 0))
            )

    # ------------------------------------------------------------------ mapping

    def residue_tone(self, residue: str) -> ResidueTone:
        """Auditory parameters for one residue under the active mapping."""
        group = RESIDUE_GROUP[residue]
        duration = self.base_duration
        amplitude = self.base_amplitude

        if self.mapping in ("direct", "random"):
            frequency = self._direct[residue]

        elif self.mapping == "hydrophobicity":
            h = HYDROPHOBICITY[residue]
            centre = float(self.cfg.get("hydrophobicity_center_frequency", 440.0))
            octave = float(self.cfg.get("hydrophobicity_octave_scale", 4.5))
            frequency = centre * 2.0 ** (h / octave)
            span = float(self.cfg.get("hydrophobicity_amplitude_span", 0.40))
            # (h + 4.5) / 9.0 maps the fixed Kyte-Doolittle range onto [0, 1].
            amplitude = self.base_amplitude * (1.0 - span + 2.0 * span * (h + 4.5) / 9.0)

        elif self.mapping == "mass":
            frequency = float(self.cfg.get("mass_hz_per_dalton", 3.0)) * MOLECULAR_MASS[residue]

        elif self.mapping == "pi":
            frequency = float(self.cfg.get("pi_hz_per_unit", 60.0)) * ISOELECTRIC_POINT[residue]

        elif self.mapping == "rhythm":
            frequency = self._direct[residue]
            duration = float(self.group_duration.get(group, self.base_duration))
            amplitude = float(self.group_amplitude.get(group, self.base_amplitude))

        else:  # pragma: no cover - guarded in __init__
            raise ValueError(self.mapping)

        frequency = float(np.clip(frequency, self.min_frequency, self.max_frequency))
        amplitude = float(np.clip(amplitude, 0.0, 1.0))
        duration = float(max(duration, 1.0 / self.sample_rate))

        return ResidueTone(
            frequency=frequency,
            amplitude=amplitude,
            duration=duration,
            mod_index=float(self.timbre_index.get(group, 0.0)),
            mod_frequency=float(self.timbre_frequency.get(group, 0.0)),
        )

    def frequency_table(self) -> dict:
        """The residue -> frequency assignment of the active mapping (for logging)."""
        return {aa: self.residue_tone(aa).frequency for aa in ALPHABET}

    # --------------------------------------------------------------- synthesis

    def _envelope(self, n_samples: int, ramp: int) -> np.ndarray:
        """g(t; D): complementary raised-cosine attack and release, unit sustain.

        sin^2 attack and cos^2 release so that a crossfade of exactly `ramp` samples
        between consecutive tones sums to one.
        """
        env = np.ones(n_samples, dtype=np.float64)
        ramp = int(min(ramp, n_samples // 2))
        if ramp > 0:
            k = np.arange(ramp, dtype=np.float64) / ramp
            rise = np.sin(0.5 * np.pi * k) ** 2
            env[:ramp] = rise
            env[n_samples - ramp:] = rise[::-1]
        return env

    def synthesize(self, sequence: str) -> np.ndarray:
        """Overlap-add the residue tones of `sequence` into one waveform."""
        sequence = clean_sequence(sequence)
        if not is_canonical(sequence):
            raise ValueError("sequence contains non-canonical residues; filter it first")

        sr = self.sample_rate
        tones = [self.residue_tone(residue) for residue in sequence]
        lengths = [max(1, int(round(tone.duration * sr))) for tone in tones]

        # The crossfade can never exceed the shortest ramp, otherwise the overlap-add
        # would not sum back to unity.
        ramps = [max(1, int(round(self.ramp_fraction * n))) for n in lengths]
        xfade = int(round(self.crossfade * sr))
        xfade = max(0, min([xfade] + ramps + [min(lengths) // 2]))

        hops = [max(1, n - xfade) for n in lengths[:-1]]
        total = int(sum(hops) + lengths[-1]) if len(lengths) > 1 else lengths[0]
        signal = np.zeros(total, dtype=np.float64)

        phase = 0.0
        start = 0
        for tone, n_samples, ramp in zip(tones, lengths, ramps):
            t = np.arange(n_samples, dtype=np.float64) / sr
            tau = (
                tone.mod_index * np.sin(2.0 * np.pi * tone.mod_frequency * t)
                if tone.mod_index > 0.0 and tone.mod_frequency > 0.0
                else 0.0
            )
            env = self._envelope(n_samples, max(ramp, xfade))
            wave = tone.amplitude * env * np.sin(2.0 * np.pi * tone.frequency * t + phase + tau)

            signal[start:start + n_samples] += wave

            # Continuous phase: no discontinuity at tone boundaries.
            phase = float((phase + 2.0 * np.pi * tone.frequency * tone.duration) % (2.0 * np.pi))
            start += max(1, n_samples - xfade)

        return self.postprocess(signal)

    def postprocess(self, signal: np.ndarray) -> np.ndarray:
        """Anti-alias low-pass and peak normalization (Algorithm 1, step 4)."""
        signal = np.asarray(signal, dtype=np.float64)

        if bool(self.cfg.get("antialias", True)) and signal.size > 0:
            signal = _lowpass(
                signal,
                sample_rate=self.sample_rate,
                cutoff=float(self.cfg.get("antialias_cutoff_fraction", 0.45)) * self.sample_rate,
                order=int(self.cfg.get("antialias_order", 8)),
            )

        peak = float(np.max(np.abs(signal))) if signal.size else 0.0
        if peak > 0.0:
            signal = signal * (self.peak / peak)
        return signal.astype(np.float32, copy=False)

    # ------------------------------------------------------------------- output

    def write_wav(self, sequence: str, path: str | Path) -> Path:
        """Synthesize `sequence` and write a mono 16-bit WAV file."""
        import soundfile as sf

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), self.synthesize(sequence), self.sample_rate, subtype="PCM_16")
        return path


def random_frequency_table(direct: dict, seed: int = 0) -> dict:
    """One fixed random one-to-one amino-acid -> frequency assignment.

    Used for the control experiment of Section IV-G. The permutation depends only on `seed`,
    so the control is reproducible, and it reuses exactly the frequency values of the direct
    table, so only the assignment changes.
    """
    residues = list(ALPHABET)
    values = [direct[aa] for aa in residues]
    permuted = np.random.RandomState(int(seed)).permutation(len(values))
    return {residues[i]: float(values[permuted[i]]) for i in range(len(residues))}


def _lowpass(signal: np.ndarray, sample_rate: int, cutoff: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth low-pass; falls back gracefully on very short signals."""
    from scipy.signal import butter, sosfilt, sosfiltfilt

    nyquist = 0.5 * sample_rate
    cutoff = float(min(max(cutoff, 1.0), nyquist * 0.999))
    sos = butter(int(order), cutoff / nyquist, btype="low", output="sos")

    # sosfiltfilt needs some padding room; sosfilt works on anything.
    if signal.size > 6 * (int(order) + 1):
        return sosfiltfilt(sos, signal)
    return sosfilt(sos, signal)


def sonify_sequence(sequence: str, config: dict, mapping: str = "direct") -> np.ndarray:
    """Convenience wrapper: one sequence, one waveform."""
    return Sonifier(config, mapping=mapping).synthesize(sequence)
