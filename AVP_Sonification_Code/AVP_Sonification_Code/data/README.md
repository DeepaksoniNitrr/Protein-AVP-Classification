# Data directory

**No dataset ships with this package.** Download the ENNAVIA benchmark from the original source
and place the FASTA files here yourself.

Source: <https://research.timmons.eu/ennavia-dataset/>
(P. B. Timmons and C. M. Hewage, *ENNAVIA*, Briefings in Bioinformatics 22(6), 2021.)

## Expected layout

```
data/raw/ENNAVIA-A/positive.fasta    AVP
data/raw/ENNAVIA-A/negative.fasta    experimentally validated non-antiviral
data/raw/ENNAVIA-B/positive.fasta    AVP
data/raw/ENNAVIA-B/negative.fasta    random non-secretory
data/raw/ENNAVIA-C/positive.fasta    anti-coronavirus
data/raw/ENNAVIA-C/negative.fasta    experimentally validated non-antiviral
data/raw/ENNAVIA-D/positive.fasta    anti-coronavirus
data/raw/ENNAVIA-D/negative.fasta    random non-secretory
```

Short directory names are also accepted: `data/raw/A/`, `data/raw/B/`, and so on.
File names may be `positive.fasta` / `negative.fasta`, `pos.fasta` / `neg.fasta`,
`positives.fasta` / `negatives.fasta`, or carry a `.fa` / `.fas` / `.txt` extension.

## Class sizes the code expects (manuscript Table I)

| Subset | Positive | Negative | Total |
| --- | --- | --- | --- |
| ENNAVIA-A | 577 | 420 | 997 |
| ENNAVIA-B | 577 | 597 | 1174 |
| ENNAVIA-C | 109 | 356 | 465 |
| ENNAVIA-D | 109 | 539 | 648 |

`python run.py splits` reproduces the published per-class train/validation/test counts when the
class sizes match. If they do not, it prints a warning and falls back to a ratio-based 70:15:15
split so the difference is visible rather than silent.

## Sequence handling

- Only the 20 canonical amino acids are sonified. A peptide containing `B`, `J`, `O`, `U`, `X`
  or `Z` is skipped and listed in `data/splits/<SUBSET>_skipped.csv`.
- Lower-case residues are upper-cased; `*` and `-` are stripped.
- Exact duplicate sequences within a subset are dropped (the first occurrence is kept) and
  recorded in the skipped file, so no peptide can reach two partitions.

## Generated directories

`data/splits/`, `data/audio/` and `data/images/` are created by the pipeline and are not
part of this package.
