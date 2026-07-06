# Reproducing the Experiments

## Environment

Create a fresh Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

The default configs download PubMedBERT from Hugging Face:

```text
microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract
```

Set `local_files_only` to `true` in a config only if the backbone is already cached locally.

## Prepare DDI2013

Prepare the TSV files described in `docs/DATA.md`:

```text
data/ddi/train.tsv
data/ddi/dev.tsv
data/ddi/test.tsv
```

The repository intentionally ignores `data/ddi/` so licensed data are not committed accidentally.

## Train Core Models

Plain PubMedBERT:

```bash
python -m codire.train --config configs/ddi_plain_pubmedbert_7ep.json
```

Hard swapped-label supervision:

```bash
python -m codire.train --config configs/ddi_hard_swap_pubmedbert_7ep.json
```

SPO / role-exchange consistency objective:

```bash
python -m codire.train --config configs/ddi_spo_pubmedbert_7ep.json
```

Symmetric-pair architecture baseline:

```bash
python -m codire.train --config configs/ddi_symmetric_pair_pubmedbert_7ep.json
```

Full distillation uses the hard-swap model as the default teacher checkpoint:

```bash
python -m codire.train --config configs/ddi_full_distill_pubmedbert_7ep.json
```

For three-seed results, duplicate a config and set `seed` and `output_dir` to the desired values, for example `42`, `13`, and `87`.

## Analyze Swap Consistency

After checkpoints are trained:

```bash
python scripts/analyze_ddi_consistency.py \
  --methods plain,hard_swap,spoeq,symmetric_pair,distill_full \
  --out-dir analysis/ddi_consistency
```

This writes:

```text
analysis/ddi_consistency/method_summary.csv
analysis/ddi_consistency/per_class_metrics.csv
analysis/ddi_consistency/conflict_reduction.csv
analysis/ddi_consistency/kg_conflict_proxy.csv
analysis/ddi_consistency/predictions_*.jsonl
```

Bootstrap Swap+ confidence intervals and paired sign tests:

```bash
python scripts/bootstrap_swap_significance.py \
  --plain analysis/ddi_consistency/predictions_plain.jsonl \
  --methods analysis/ddi_consistency/predictions_hard_swap.jsonl \
            analysis/ddi_consistency/predictions_spoeq.jsonl \
            analysis/ddi_consistency/predictions_distill_full.jsonl
```

## Regenerate Figure 2

The aggregate CSVs used for the manuscript figure are included:

```bash
python scripts/make_figure2_nature.py
```

The regenerated outputs are written to `figures/figure2_reliability_deployment_analysis.{svg,pdf,png}`.
