# Public Release Checklist

This checklist is for publishing the paper publicly with a stable DOI and a companion code repository.

## 1. Zenodo Paper Record

Create one Zenodo record for the preprint first.

- Record type: `Publication`
- Publication type: `Preprint` if the Zenodo form offers it
- Title: `Staged Learned Coordinates for Gradient Boosted Trees on Continuous Tabular Data`
- Creator:
  - Family name: `Parmar`
  - Given names: `Aditya Veer`
  - Affiliation: `Canonical ML`
  - Email: `aditya@canonical.ml`
- Publication date: use the date you publish the record on Zenodo
  - If you publish today, use `2026-05-05`
- License: `Creative Commons Attribution 4.0 International (CC BY 4.0)`
- Keywords:
  - `tabular machine learning`
  - `gradient boosted trees`
  - `representation learning`
  - `learned coordinates`
  - `gradient boosting`
- Description: copy from `paper/ZENODO_METADATA.md`

Upload these files:

- `paper/main.pdf`
- `paper/arxiv_submission_20260404.tar.gz`

Optional:

- a short plain-text note describing the contents of the source bundle

## 2. GitHub Repository

Use the code repository as the reproducibility companion, not as the canonical citation record.

Suggested repository contents:

- source code under `learned_coordinates/`
- paper source under `paper/`
- root `README.md`
- reproduction commands

Recommended release assets:

- attach `paper/main.pdf` to the first GitHub release
- attach `paper/arxiv_submission_20260404.tar.gz` to the first GitHub release

Before making the repository public:

- confirm the MIT code license is present
- confirm no large local `results/` trees are tracked
- confirm no personal secrets or machine-specific files are committed

## 3. After Zenodo Publishes

Once Zenodo assigns the DOI:

- add the DOI link to the top of `README.md`
- create a GitHub release tagged to the public snapshot
- optionally connect the GitHub repo to Zenodo for future versioned releases

Citation string:

`Aditya Veer Parmar (2026). Staged Learned Coordinates for Gradient Boosted Trees on Continuous Tabular Data. Zenodo. https://doi.org/10.5281/zenodo.20033698`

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

## 4. Final Sanity Checks

- `paper/main.pdf` opens and has the correct author email
- the Zenodo metadata exactly matches the paper title and author name
- the source bundle compiles locally
- the README explains how to regenerate the main results
- the DOI appears in the Zenodo landing page before you announce the paper publicly
