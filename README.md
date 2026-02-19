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
  --prompt-mode probes `
  --out_prefix outputs/holyoak83
```

Outputs:
- `outputs/holyoak83.jsonl`: per-item JSON (model output, parsed schema, per-item metrics). If a repair was attempted, `model_output_raw` is the repaired output and `model_output_raw_initial` stores the original.
- `outputs/holyoak83_summary.json`: dataset summary metrics grouped by `task_type`
- `outputs/holyoak83.csv`: flattened per-item table (key metrics + parse/mapping validity)
- `outputs/holyoak83.md`: markdown report with dataset summary and top mappings per item

Notes:
- `probes` mode runs three capability probes per item: mapping, schema abstraction, and transfer.
- Mapping probe requires both `role_mapping` and predicate-level `relation_mappings`.
- Mapping probe now also returns `pair_inferences` (`src`, `tgt`, `why_related`) for explicit pair-level rationale.
- Transfer probe now returns `novel_analogy` (a fresh analogy sentence generated from source-target structure).
- Summary now reports `mean_alignment_quality`, `mean_abstraction_quality`, `mean_transfer_correctness`, and `relation_failure_rate`.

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
  --prompt-mode probes `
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
- `probes` (default): request mapping/schema/transfer via separate strict JSON probes
- `full`: request full mappings + quality score in one response
- `light`: request only `quality_score` for faster quality/discrimination runs

Context budget controls:
- `--context-window`: max input context budget used by runner (model-aware defaults: `8B -> 6000`, `70B -> 360000`)
- `--output-tokens`: reserved generation budget (default `700`)
- If an item exceeds budget, source/target text is auto-truncated with `truncated_input=true` in outputs.

## Run any corpus study by name

Generic study configs are now provided under `src/studies/specs/` for:

- `antonietti01`
- `antonietti01b`
- `bassok90`
- `caplan99`
- `duncker45`
- `gentner09`
- `gentner86`
- `gick83`
- `holyoak80`
- `holyoak84`
- `holyoak87`
- `keane87`
- `keane95`
- `kurtz07`
- `ratterman98`
- `trench20`
- `wharton94`
- `wharton96`

Run one study (no `--corpus` needed; it uses the YAML `root`):

```powershell
python -m src.eval.run `
  --study wharton96 `
  --provider groq `
  --model "llama-3.1-8b-instant" `
  --prompt-mode probes `
  --out_prefix outputs/wharton96
```

Run all configured generic studies:

```powershell
$studies = @(
  "antonietti01","antonietti01b","bassok90","caplan99","duncker45",
  "gentner09","gentner86","gick83","holyoak80","holyoak84","holyoak87",
  "keane87","keane95","kurtz07","ratterman98","trench20","wharton94","wharton96"
)
foreach ($s in $studies) {
  python -m src.eval.run --study $s --provider groq --model "llama-3.1-8b-instant" --prompt-mode probes --out_prefix ("outputs/" + $s)
}
```

## Tests (optional)

```powershell
pip install pytest
pytest -q
```
