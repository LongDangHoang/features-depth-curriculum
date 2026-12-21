# Rewrite pipeline with the Gemini Batch API

Runner (`features_depth_curriculum.data.rewrite_gemini`) for generating and auditing story rewrites
through the Gemini Developer API with the `google-genai` SDK (50% Batch API discount), backed by the
same story-ID claims and validation as `data/rewrite.py`.

## Setup

Export `GEMINI_API_KEY` (or `GOOGLE_API_KEY`); if it is in the repository `.env` (gitignored), load it
with `set -a; source .env; set +a`. Point `FDC_DATA` at the data root (defaults to `data/`).
`--thinking-level` and `--judge-thinking-level` default to `low`. Pass `--split val` when rewriting
validation candidates.

## Calibration (100 rewrites + 4x8 judge + report)

```bash
uv run --group gemini python -m features_depth_curriculum.data.rewrite_gemini trial \
  --fact tree_advisor_effects \
  --run cal_3f_low \
  --model gemini-3-flash-preview \
  --thinking-level low \
  --target-rewrites 100 \
  --judge
```

## Bulk 5M run via Batch API (~$7 for 5M tokens on `gemini-3-flash-preview` `LOW`)

`run-to-target` claims stories in chunks (default 400 batches = 6,000 stories, staying under
Tier 1's 3M enqueued-token cap), submits each chunk as a batch job, downloads
the output file, salvages batches with `<= 3` invalid stories by declining only the failing story
IDs (avoiding costly full-batch online repairs), repairs larger failures concurrently, and saves
sequentially via `rewrite.save_rewrites`. Job metadata is persisted under
`DATA_ROOT/rewrite/<fact>/<run>/batch_jobs/` so interrupted runs resume cleanly.

```bash
uv run --group gemini python -m features_depth_curriculum.data.rewrite_gemini run-to-target \
  --fact tree_advisor_effects \
  --run effects1-batch1 \
  --model gemini-3-flash-preview \
  --thinking-level low \
  --chunk-batches 400 \
  --target-prefix effects1- \
  --target-bytes 20000000
```

## Evenly-spaced judge audit, assembly, and report

```bash
uv run --group gemini python -m features_depth_curriculum.data.rewrite_gemini judge \
  --fact tree_advisor_effects \
  --run effects1-batch1 \
  --judge-model gemini-3.1-pro-preview \
  --judge-thinking-level low \
  --windows 10 \
  --count 8

uv run python -m features_depth_curriculum.data.rewrite assemble --fact tree_advisor_effects --run effects1-batch1
uv run python -m features_depth_curriculum.data.rewrite report --run effects1-batch1
```
