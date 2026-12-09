"""Fixed biochemical lookup tables for the 20 canonical amino acids.

The manuscript states that hydrophobicity, molecular mass and isoelectric point were taken
from standard amino-acid property tables, were *not* re-estimated from the ENNAVIA data and
were *not* normalized before sonification. The tables below are therefore constants and no
function in this module touches the dataset.

Sources
-------
hydropathy : Kyte, J. and Doolittle, R.F. (1982) J. Mol. Biol. 157:105-132.
mass       : average molecular weight of the free amino acid, g/mol.
pI         : isoelectric point of the free amino acid.
"""

from __future__ import annotations

# One-letter codes, sorted. The index in this string defines the `direct` mapping order.
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

NON_CANONICAL = set("BJOUXZ")

# Kyte-Doolittle hydropathy index (range -4.5 .. 4.5)
HYDROPHOBICITY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Average molecular weight of the free amino acid (g/mol), range 75.07 .. 204.23
MOLECULAR_MASS = {
    "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
    "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
    "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
    "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
}

# Isoelectric point, range 2.77 .. 10.76
ISOELECTRIC_POINT = {
    "A": 6.00, "C": 5.07, "D": 2.77, "E": 3.22, "F": 5.48,
    "G": 5.97, "H": 7.59, "I": 6.02, "K": 9.74, "L": 5.98,
    "M": 5.74, "N": 5.41, "P": 6.30, "Q": 5.65, "R": 10.76,
    "S": 5.68, "T": 5.60, "V": 5.96, "W": 5.89, "Y": 5.66,
}

# Residue groups used by the rhythm-dynamics mapping and by the timbre term.
# The five groups partition the 20 canonical residues exactly.
RESIDUE_GROUP = {
    "G": "nonpolar_aliphatic", "A": "nonpolar_aliphatic", "V": "nonpolar_aliphatic",
    "L": "nonpolar_aliphatic", "I": "nonpolar_aliphatic", "M": "nonpolar_aliphatic",
    "P": "nonpolar_aliphatic",
    "F": "aromatic", "W": "aromatic", "Y": "aromatic",
    "S": "polar_uncharged", "T": "polar_uncharged", "C": "polar_uncharged",
    "N": "polar_uncharged", "Q": "polar_uncharged",
    "K": "positive", "R": "positive", "H": "positive",
    "D": "negative", "E": "negative",
}

GROUP_NAMES = (
    "nonpolar_aliphatic",
    "aromatic",
    "polar_uncharged",
    "positive",
    "negative",
)


def direct_frequency_table(base_frequency: float = 220.0, semitone_step: int = 1) -> dict:
    """Fixed frequency per amino acid: a semitone ladder over the sorted alphabet.

    f(a) = base_frequency * 2 ** (semitone_step * index(a) / 12)
    """
    return {
        aa: float(base_frequency) * 2.0 ** (semitone_step * i / 12.0)
        for i, aa in enumerate(ALPHABET)
    }


def clean_sequence(sequence: str) -> str:
    """Upper-case a peptide sequence and strip gap/stop characters and whitespace."""
    return (
        "".join(sequence.split())
        .upper()
        .replace("*", "")
        .replace("-", "")
        .replace(".", "")
    )


def is_canonical(sequence: str) -> bool:
    """True when every residue is one of the 20 canonical amino acids."""
    return len(sequence) > 0 and all(residue in HYDROPHOBICITY for residue in sequence)


def non_canonical_residues(sequence: str) -> str:
    """The distinct residues of `sequence` that are not canonical, in order of appearance."""
    seen, out = set(), []
    for residue in sequence:
        if residue not in HYDROPHOBICITY and residue not in seen:
            seen.add(residue)
            out.append(residue)
    return "".join(out)


# Sanity checks on the tables themselves (cheap, run at import).
assert len(ALPHABET) == 20
for _table in (HYDROPHOBICITY, MOLECULAR_MASS, ISOELECTRIC_POINT, RESIDUE_GROUP):
    assert set(_table) == set(ALPHABET), "lookup table does not cover the canonical alphabet"
assert set(RESIDUE_GROUP.values()) == set(GROUP_NAMES)
