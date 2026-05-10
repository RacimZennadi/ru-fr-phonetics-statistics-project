# Statistics Research Project

This repository implements the analysis pipeline for the M1 Computational Linguistics project on acoustic and neural representations in the Russian French interference corpus.

## Layout

- `src/`: pipeline scripts
- `data/processed/`: parsed tokens and derived features
- `data/interim/`: temporary artifacts for intermediate stages
- `results/figures/`: plots
- `results/tables/`: statistical summaries
- `params.yaml`: all stage parameters
- `dvc.yaml`: pipeline definition

## Pipeline stages

1. `parse_corpus`
2. `extract_acoustics`
3. `extract_neural_whisper`
4. `extract_neural_xlsr`
5. `normalise`
6. `analyse`

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
dvc repro parse_corpus
```

Or run the full pipeline once the later stages are implemented:

```bash
dvc repro
```

## Notes

- Raw corpus files stay in `ru-fr_interference/ru-fr_interference/2`.
- `parse_corpus` reads all settings from `params.yaml`.
- Future stages are scaffolded and registered in DVC, with placeholder scripts in `src/`.
