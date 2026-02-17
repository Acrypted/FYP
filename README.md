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
  --prompt-mode full `
  --out_prefix outputs/holyoak83
```

Outputs:
- `outputs/holyoak83.jsonl`: per-item JSON (model output, parsed schema, per-item metrics). If a repair was attempted, `model_output_raw` is the repaired output and `model_output_raw_initial` stores the original.
- `outputs/holyoak83_summary.json`: dataset summary metrics grouped by `task_type`
- `outputs/holyoak83.csv`: flattened per-item table (key metrics + parse/mapping validity)
- `outputs/holyoak83.md`: markdown report with dataset summary and top mappings per item

Notes:
- Holyoak83 `full` mode now uses an analogy-evaluator schema with `is_analogy`, `confidence`, `relational_schema`, `role_mapping`, `surface_similarity_notes`, and `candidate_inferences`.
- `quality_score` is computed from metrics; the raw model score is preserved as `quality_score_model`.
- `valid_mapping` indicates whether mapped concepts were grounded in the source/target text.

## Run: Markman97

Place the Markman97 stimuli under:

`data/raw/corpus/Markman97/`

Run:

```powershell
python -m src.eval.run `
  --study markman97 `
  --corpus "./data/raw/corpus/Markman97" `
  --provider local `
  --model "Qwen/Qwen2.5-1.5B-Instruct" `
  --prompt-mode full `
  --out_prefix outputs/markman97
```

Notes:
- The loader prefers `MK97_*` files when both `MK97_*` and `Markman97_*` variants are present.
- Item pairing is source x target Cartesian, to measure analogical strength across all pairings.
- This corpus currently has no built-in binary gold labels, so AUC remains `null` unless labels are added.

## Run: Groq API (larger hosted models)

Set your Groq API key:

```powershell
$env:GROQ_API_KEY="YOUR_GROQ_KEY"
```

Optional:
- `GROQ_BASE_URL` (default: `https://api.groq.com/openai/v1`)
- `GROQ_TIMEOUT_SECONDS` (default: `120`)

Run:

```powershell
python -m src.eval.run `
  --study markman97 `
  --corpus "./data/raw/corpus/Markman97" `
  --provider groq `
  --model "llama-3.3-70b-versatile" `
  --prompt-mode full `
  --out_prefix outputs/markman97_groq
```

## Add a new study via YAML (no code changes)

Run:

```powershell
python -m src.eval.run `
  --study-config path/to/study.yaml `
  --corpus "./data/raw/corpus/SomeStudy" `
  --provider local `
  --model "Qwen/Qwen2.5-1.5B-Instruct" `
  --prompt-mode full `
  --out_prefix outputs/somestudy
```

YAML supports:
- auto Source/Target detection
- pairing strategies: `by_stem`, `by_folder`, `cartesian`
- optional task rules and gold-label rules
- capability gating (stimuli-only studies compute diagnostics only)

Prompt modes:
- `full` (default): request full mappings + quality score
- `light`: request only `quality_score` for faster quality/discrimination runs

## Tests (optional)

```powershell
pip install pytest
pytest -q
```
