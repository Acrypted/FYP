# Analogy Evaluation Pipeline (Psychology Analogy Studies)

Study-oriented evaluation pipeline for classic analogy corpora (e.g., Holyoak & Thagard / Gentner-style stimuli).

Key features:
- Local LLM inference via Hugging Face `transformers`
- Study-specific loaders/prompts/parsers via a `StudySpec` interface
- Metric capability gating to avoid degenerate scores (`null` when undefined)
- JSONL + summary JSON outputs for statistical analysis

## Repository structure

- `src/studies/`: study specs (stimulus loading, prompt building, output parsing, metric gating)
- `src/eval/run.py`: canonical study runner (recommended)
- `src/metrics/`: metric implementations
- `llm_clients.py`: local/HF model client wrapper used by runners
- `data/raw/corpus/`: put corpus folders here
- `outputs/`: run outputs (ignored by git)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If you need to download a gated model from Hugging Face:

```powershell
$env:HUGGINGFACEHUB_API_TOKEN="YOUR_TOKEN"
```

## Run: Holyoak83

Place the Holyoak83 stimuli under:

`data/raw/corpus/Holyoak83/`

Run:

```powershell
python -m src.eval.run `
  --study holyoak83 `
  --corpus "./data/raw/corpus/Holyoak83" `
  --provider local `
  --model "Qwen/Qwen2.5-1.5B-Instruct" `
  --out_prefix outputs/holyoak83
```

Outputs:
- `outputs/holyoak83.jsonl`: per-item JSON (raw model output, parsed schema, per-item metrics)
- `outputs/holyoak83_summary.json`: dataset summary metrics grouped by `task_type`

## Add a new study via YAML (no code changes)

Run:

```powershell
python -m src.eval.run `
  --study-config path/to/study.yaml `
  --corpus "./data/raw/corpus/SomeStudy" `
  --provider local `
  --model "Qwen/Qwen2.5-1.5B-Instruct" `
  --out_prefix outputs/somestudy
```

YAML supports:
- auto Source/Target detection
- pairing strategies: `by_stem`, `by_folder`, `cartesian`
- optional task rules and gold-label rules
- capability gating (stimuli-only studies compute diagnostics only)

## Tests (optional)

```powershell
pip install pytest
pytest -q
```
