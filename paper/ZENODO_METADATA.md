# Zenodo Metadata

Use the following values for the first public preprint release.

## Basic Information

- Record type: `Publication`
- Publication subtype: `Preprint` if available
- Title: `Staged Learned Coordinates for Gradient Boosted Trees on Continuous Tabular Data`
- Publication date: use the Zenodo publication date
- Language: `English`
- License: `Creative Commons Attribution 4.0 International (CC BY 4.0)`

## Creator

- Family name: `Parmar`
- Given names: `Aditya Veer`
- Affiliation: `Canonical ML`
- Email: `aditya@canonical.ml`
- Location: `Bangalore, India`

## Description

```text
Axis-aligned boosted trees are strong on tabular data but highly sensitive to feature coordinates. We study learned coordinate preconditioning for budgeted gradient boosted trees, asking how much cumulative tree complexity is required to reach a strong fraction of an unconstrained boosted-tree baseline. On synthetic rotated and lifted tasks, learned coordinates reduce target-prefix complexity from hundreds of leaves to tens while remaining neutral on a tree-native piecewise control. On real continuous datasets, append-style transforms are too easy for trees to ignore; replacing the numeric block with a learned remap is the structural change that makes transfer effective. No single static supervision objective is robust across datasets: probability supervision preserves early geometric gains, whereas teacher-margin supervision mainly improves late fidelity. We therefore introduce a staged probability-to-teacher remap that allocates early boosting rounds to a probability-trained view and later rounds to a teacher-remap view. On a seven-dataset continuous benchmark, the staged recipe achieves the best average complexity-at-target rank among the primary single-recipe baselines. On a frozen four-dataset held-out pack, it matches or improves target-prefix complexity on all four datasets and clipped prefix area on three, with no catastrophic regression against the probability-remap baseline. Mixed-data gains are smaller and less uniform, suggesting that heterogeneous tabular problems need stronger locality or type-aware handling.
```

## Keywords

- `tabular machine learning`
- `gradient boosted trees`
- `gradient boosting`
- `representation learning`
- `learned coordinates`
- `continuous tabular data`

## Files To Upload

- `paper/main.pdf`
- `paper/arxiv_submission_20260404.tar.gz`

## Recommended Notes

Short note for the description or additional notes field:

```text
This Zenodo record is the canonical public preprint release. The accompanying code and reproducibility materials are maintained in the companion GitHub repository.
```

## Citation Template

Plain citation:

```text
Aditya Veer Parmar (2026). Staged Learned Coordinates for Gradient Boosted Trees on Continuous Tabular Data. Zenodo. https://doi.org/10.5281/zenodo.20033698
```

BibTeX:

```bibtex
@misc{parmar2026staged,
  author = {Parmar, Aditya Veer},
  title = {Staged Learned Coordinates for Gradient Boosted Trees on Continuous Tabular Data},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.20033698},
  url = {https://doi.org/10.5281/zenodo.20033698}
}
```
