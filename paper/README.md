# Paper Draft Assets

This directory contains an arXiv-style LaTeX draft built from the checked-in `learned_coordinates` experiment artifacts.

## Files

- `main.tex`: paper draft
- `references.bib`: placeholder bibliography entries with `TODO` tags
- `prepare_artifacts.py`: regenerates tables, figures, and the artifact note from repo outputs
- `generated/artifact_note.md`: brief provenance note listing the exact result folders, metric files, and missing pieces
- `generated/tables/*.csv`, `generated/tables/*.tex`: table intermediates used by the paper
- `generated/figures/*.pdf`: figures used by the paper
- `TODOS.md`: remaining open items before submission

## Regeneration

From the repo root:

```bash
uv run python paper/prepare_artifacts.py
```

This reads the existing result folders under `results/` and writes the current tables and figures into `paper/generated/`.

## Provenance

The exact result folders and metric files used for the draft are recorded in [generated/artifact_note.md](generated/artifact_note.md).

## Known gap

The repo contains `run_continuous_heldout_pack.py`, but no completed `continuous_heldout_pack_*` result directory was present locally when this draft was assembled. The held-out validation table and figure therefore contain explicit `TODO` placeholders rather than invented numbers.
