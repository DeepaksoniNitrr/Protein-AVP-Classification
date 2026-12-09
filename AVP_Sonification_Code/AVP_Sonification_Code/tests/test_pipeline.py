"""Dataset-free tests.

    pytest -q

Every test runs on synthetic peptide strings or random tensors. Nothing here produces an
experimental result and no value in this file may be quoted as one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.amino_acids import (  # noqa: E402
    ALPHABET,
    HYDROPHOBICITY,
    RESIDUE_GROUP,
    clean_sequence,
    direct_frequency_table,
    is_canonical,
)
from src.data_splits import check_sequence_leakage, make_split, parse_fasta  # noqa: E402
from src.metrics import (  # noqa: E402
    aggregate_seeds,
    classification_metrics,
    confusion_counts,
    roc_auc,
    sample_std,
)
from src.pipeline import load_config  # noqa: E402
from src.sonification import MAPPINGS, Sonifier, random_frequency_table  # noqa: E402
from src.spectral import REPRESENTATIONS, feature_matrix, save_image  # noqa: E402

PEPTIDES = [
    "DLGPPISLERLDVGTNLGNAIAKLEAKELLESSD",
    "GIGKFLHSAKKFGKAFVGEIMNS",
    "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
    "ACDEFGHIKLMNPQRSTVWY",
]


@pytest.fixture(scope="module")
def config():
    return load_config()


# ----------------------------------------------------------------- lookup tables


def test_property_tables_cover_the_alphabet():
    assert len(ALPHABET) == 20
    assert set(HYDROPHOBICITY) == set(ALPHABET)
    assert set(RESIDUE_GROUP) == set(ALPHABET)


def test_direct_frequency_table_is_monotonic():
    table = direct_frequency_table(base_frequency=220.0)
    values = [table[aa] for aa in ALPHABET]
    assert values == sorted(values)
    assert values[0] == pytest.approx(220.0)
    assert values[12] == pytest.approx(440.0)      # twelve semitones is one octave


def test_sequence_cleaning():
    assert clean_sequence(" acd efg\n") == "ACDEFG"
    assert is_canonical("ACDEFG")
    assert not is_canonical("ACDXFG")
    assert not is_canonical("")


# ----------------------------------------------------------------- sonification


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_every_mapping_produces_a_finite_normalized_signal(config, mapping):
    sonifier = Sonifier(config["sonification"], mapping=mapping)
    signal = sonifier.synthesize(PEPTIDES[0])

    assert signal.ndim == 1 and signal.size > 0
    assert np.isfinite(signal).all()
    assert np.max(np.abs(signal)) <= 1.0 + 1e-6
    assert np.max(np.abs(signal)) > 0.5          # peak-normalized, not silent


def test_sonification_is_deterministic(config):
    first = Sonifier(config["sonification"], mapping="pi").synthesize(PEPTIDES[1])
    second = Sonifier(config["sonification"], mapping="pi").synthesize(PEPTIDES[1])
    assert np.array_equal(first, second)


def test_different_sequences_give_different_signals(config):
    sonifier = Sonifier(config["sonification"], mapping="mass")
    a = sonifier.synthesize(PEPTIDES[1])
    b = sonifier.synthesize(PEPTIDES[2])
    assert a.shape != b.shape or not np.array_equal(a, b)


def test_frequencies_stay_below_nyquist(config):
    for mapping in MAPPINGS:
        sonifier = Sonifier(config["sonification"], mapping=mapping)
        for residue in ALPHABET:
            assert 0 < sonifier.residue_tone(residue).frequency < sonifier.sample_rate / 2


def test_rhythm_mapping_changes_duration_not_only_pitch(config):
    sonifier = Sonifier(config["sonification"], mapping="rhythm")
    durations = {sonifier.residue_tone(aa).duration for aa in ALPHABET}
    assert len(durations) > 1, "rhythm-dynamics must vary the tone duration"


def test_random_mapping_is_a_permutation_of_the_direct_table(config):
    direct = direct_frequency_table()
    random_table = random_frequency_table(direct, seed=0)
    assert sorted(random_table.values()) == pytest.approx(sorted(direct.values()))
    assert random_table != direct
    assert random_table == random_frequency_table(direct, seed=0)   # reproducible


def test_non_canonical_sequence_is_rejected(config):
    with pytest.raises(ValueError):
        Sonifier(config["sonification"], mapping="direct").synthesize("ACDXFG")


# -------------------------------------------------------------------- spectral


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_feature_matrix_shape(config, representation):
    sonifier = Sonifier(config["sonification"], mapping="pi")
    signal = sonifier.synthesize(PEPTIDES[1])
    matrix = feature_matrix(signal, sonifier.sample_rate, representation, config["spectral"])

    assert matrix.ndim == 2 and matrix.size > 0
    assert np.isfinite(matrix).all()
    expected_bands = {"spectrogram": config["spectral"]["n_mels"],
                      "chromagram": 12,
                      "mfcc": config["spectral"]["n_mfcc"]}[representation]
    assert matrix.shape[0] == expected_bands


def test_saved_image_is_square_and_bare(config, tmp_path):
    from PIL import Image

    sonifier = Sonifier(config["sonification"], mapping="pi")
    signal = sonifier.synthesize(PEPTIDES[1])
    matrix = feature_matrix(signal, sonifier.sample_rate, "spectrogram", config["spectral"])
    path = save_image(matrix, tmp_path / "image.png", config["spectral"])

    with Image.open(path) as handle:
        size = int(config["spectral"]["image_size"])
        assert handle.size == (size, size)


def test_very_short_peptide_still_yields_an_image(config, tmp_path):
    sonifier = Sonifier(config["sonification"], mapping="direct")
    signal = sonifier.synthesize("AC")
    matrix = feature_matrix(signal, sonifier.sample_rate, "spectrogram", config["spectral"])
    assert matrix.size > 0
    save_image(matrix, tmp_path / "short.png", config["spectral"])


# ------------------------------------------------------------------- partition


def _synthetic_frame(n_positive=60, n_negative=40):
    sequences = [PEPTIDES[i % len(PEPTIDES)] + "A" * i for i in range(n_positive + n_negative)]
    frame = pd.DataFrame({
        "peptide_id": [f"p{i:04d}" for i in range(len(sequences))],
        "label": [1] * n_positive + [0] * n_negative,
        "sequence": sequences,
    })
    frame["md5"] = frame["sequence"]
    return frame


def test_split_is_stratified_and_leak_free():
    frame = _synthetic_frame()
    split = make_split(frame, subset="Z", seed=42, use_published_counts=False)

    assert set(split["split"]) == {"train", "val", "test"}
    assert not check_sequence_leakage(split)
    for label in (0, 1):
        part = split[split["label"] == label]
        assert (part["split"] == "train").sum() == pytest.approx(round(0.70 * len(part)))
        assert len(part) == len(frame[frame["label"] == label])


def test_split_is_reproducible():
    frame = _synthetic_frame()
    first = make_split(frame, subset="Z", seed=42, use_published_counts=False)
    second = make_split(frame, subset="Z", seed=42, use_published_counts=False)
    assert first["split"].tolist() == second["split"].tolist()


def test_split_seed_changes_the_assignment():
    frame = _synthetic_frame()
    first = make_split(frame, subset="Z", seed=42, use_published_counts=False)
    second = make_split(frame, subset="Z", seed=7, use_published_counts=False)
    assert first["split"].tolist() != second["split"].tolist()


def test_published_counts_are_used_when_class_sizes_match():
    frame = _synthetic_frame(n_positive=577, n_negative=420)   # ENNAVIA-A sizes
    split = make_split(frame, subset="A", seed=42, use_published_counts=True)
    positive = split[split["label"] == 1]["split"].value_counts()
    negative = split[split["label"] == 0]["split"].value_counts()

    assert (positive["train"], positive["val"], positive["test"]) == (404, 86, 87)
    assert (negative["train"], negative["val"], negative["test"]) == (294, 63, 63)


def test_fasta_parsing(tmp_path):
    path = tmp_path / "x.fasta"
    path.write_text(">one|alpha\nACDE\nFGHI\n\n>two\nKLMN\n", encoding="utf-8")
    records = parse_fasta(path)
    assert records == [("one|alpha", "ACDEFGHI"), ("two", "KLMN")]


# --------------------------------------------------------------------- metrics


def test_confusion_counts_and_accuracy():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.9, 0.2, 0.8])
    counts = confusion_counts(y_true, y_score)
    assert counts == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert classification_metrics(y_true, y_score)["accuracy"] == pytest.approx(50.0)


def test_metrics_match_hand_computed_values():
    # 8 negatives, 4 positives; 3 TP, 1 FN, 1 FP, 7 TN
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.4, 0.3, 0.3, 0.2, 0.1, 0.1, 0.0])
    scores = classification_metrics(y_true, y_score)

    assert (scores["tp"], scores["fn"], scores["fp"], scores["tn"]) == (3, 1, 1, 7)
    assert scores["accuracy"] == pytest.approx(100 * 10 / 12)
    assert scores["precision"] == pytest.approx(75.0)
    assert scores["recall"] == pytest.approx(75.0)
    assert scores["f1"] == pytest.approx(75.0)
    assert scores["mcc"] == pytest.approx(100 * (3 * 7 - 1 * 1) / np.sqrt(4 * 4 * 8 * 8))


def test_undefined_precision_and_mcc_are_zero():
    scores = classification_metrics(np.array([0, 0]), np.array([0.1, 0.2]))
    assert scores["precision"] == 0.0
    assert scores["mcc"] == 0.0


def test_auc_handles_ties_with_average_ranks():
    assert roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert roc_auc(np.array([0, 1]), np.array([0.1, 0.9])) == pytest.approx(1.0)
    assert roc_auc(np.array([1, 0]), np.array([0.1, 0.9])) == pytest.approx(0.0)
    assert roc_auc(np.array([1, 1]), np.array([0.1, 0.9])) == 0.0   # undefined -> 0


def test_auc_agrees_with_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=200)
    y_score = np.round(rng.rand(200), 2)          # deliberately many ties
    assert roc_auc(y_true, y_score) == pytest.approx(
        sklearn_metrics.roc_auc_score(y_true, y_score)
    )


def test_sample_std_uses_n_minus_one():
    assert sample_std([80.0, 84.0]) == pytest.approx(2.8284271247461903)
    assert sample_std([5.0]) == 0.0


def test_five_seed_aggregation():
    runs = [{"accuracy": value} for value in (96.0, 95.0, 97.0, 96.0, 94.0)]
    summary = aggregate_seeds(runs, metrics=("accuracy",))
    assert summary["n_runs"] == 5
    assert summary["accuracy_mean"] == pytest.approx(95.6)
    assert summary["accuracy_std"] == pytest.approx(np.std([96, 95, 97, 96, 94], ddof=1))


# ---------------------------------------------------------------------- models


@pytest.mark.parametrize("attention", ["none", "se", "cbam"])
def test_attention_modules_preserve_shape(attention):
    torch = pytest.importorskip("torch")
    from src.attention import build_attention

    module = build_attention(attention, channels=64)
    x = torch.randn(2, 64, 8, 8)
    assert module(x).shape == x.shape


def test_all_nine_configurations_forward_and_backward(config):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models import all_configurations, build_model

    local = load_config()
    local["model"]["pretrained"] = False      # no weight download in the test suite
    size = 299
    batch = torch.randn(2, 3, size, size)

    for backbone, attention in all_configurations(local):
        model = build_model(backbone, attention, local)
        logits = model(batch)
        assert logits.shape == (2,)

        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.tensor([0.0, 1.0])
        ) + 0.01 * torch.sum(model.l2_weight() ** 2)
        loss.backward()
        assert torch.isfinite(loss)


def test_pretrained_backbones_freeze_everything_but_the_last_stage():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models import build_model

    local = load_config()
    local["model"]["pretrained"] = False

    resnet = build_model("resnet50", "cbam", local)
    assert all(not p.requires_grad for p in resnet.features.layer3.parameters())
    assert all(p.requires_grad for p in resnet.features.layer4.parameters())

    inception = build_model("inceptionv3", "se", local)
    assert all(not p.requires_grad for p in inception.features.Mixed_6e.parameters())
    assert all(p.requires_grad for p in inception.features.Mixed_7c.parameters())


def test_feature_map_has_2048_channels_for_pretrained_backbones():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models import build_model

    local = load_config()
    local["model"]["pretrained"] = False
    batch = torch.randn(1, 3, 299, 299)

    for backbone in ("resnet50", "inceptionv3"):
        model = build_model(backbone, "se", local)
        model.eval()
        with torch.no_grad():
            features = model.forward_features(batch)
        assert features.shape[1] == 2048


def test_frozen_batchnorm_stays_in_eval_mode():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models import build_model

    local = load_config()
    local["model"]["pretrained"] = False
    model = build_model("resnet50", "none", local)
    model.train()
    assert not model.features.layer1.training    # frozen stage
    assert model.features.layer4.training        # fine-tuned stage


# ---------------------------------------------------------------- learning rate


def test_lr_schedule_decays_by_the_configured_factor():
    from src.train import make_lr_lambda

    lr_lambda = make_lr_lambda(decay_rate=0.9, decay_steps=10000, staircase=False)
    assert lr_lambda(0) == pytest.approx(1.0)
    assert lr_lambda(10000) == pytest.approx(0.9)
    assert lr_lambda(20000) == pytest.approx(0.81)

    staircase = make_lr_lambda(decay_rate=0.9, decay_steps=10000, staircase=True)
    assert staircase(9999) == pytest.approx(1.0)
    assert staircase(10000) == pytest.approx(0.9)


# -------------------------------------------------------------------- Grad-CAM


def test_gradcam_returns_a_normalized_map():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.gradcam import gradcam_map, select_examples

    local = load_config()
    local["model"]["pretrained"] = False
    from src.models import build_model

    model = build_model("inceptionv3", "se", local)
    cam, probability = gradcam_map(model, torch.randn(1, 3, 299, 299))

    assert cam.ndim == 2 and cam.shape == (8, 8)       # final InceptionV3 resolution
    assert 0.0 <= float(cam.min()) and float(cam.max()) <= 1.0
    assert 0.0 <= probability <= 1.0

    predictions = pd.DataFrame({
        "peptide_id": ["a", "b", "c", "d"],
        "y_true": [1, 1, 0, 0],
        "y_score": [0.9, 0.2, 0.1, 0.8],
    })
    chosen = select_examples(predictions)
    assert chosen == {"TP": "a", "TN": "c", "FN": "b", "FP": "d"}


# ----------------------------------------------------------------------- config


def test_default_config_matches_the_reported_protocol(config):
    assert config["train"]["batch_size"] == 32
    assert config["train"]["max_epochs"] == 200
    assert config["train"]["learning_rate"] == pytest.approx(1e-4)
    assert config["train"]["dropout"] == pytest.approx(0.5)
    assert config["train"]["l2_lambda"] == pytest.approx(0.01)
    assert config["train"]["early_stopping_patience"] == 25
    assert config["train"]["seeds"] == [42, 123, 2024, 3407, 7777]
    assert config["train"]["input_size"] == 299
    assert config["split"]["ratios"] == [0.70, 0.15, 0.15]
    assert config["split"]["seed"] == 42
    assert config["sonification"]["sample_rate"] == 44100
    assert config["spectral"]["n_mels"] == 128
    assert config["spectral"]["fmax"] == 8000
    assert config["spectral"]["n_mfcc"] == 13
    assert config["model"]["se_reduction"] == 16
    assert config["model"]["cbam_reduction"] == 8
    assert config["model"]["cbam_spatial_kernel"] == 7
    assert config["augmentation"]["brightness_range"] == [0.8, 1.2]
