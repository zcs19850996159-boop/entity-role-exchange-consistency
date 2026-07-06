# Entity-Role Exchange Consistency

Reproducibility materials for **Entity-Role Exchange Consistency for Reliable Biomedical Knowledge Extraction**.

This repository contains the training, evaluation, consistency-analysis, result-table, and figure-generation materials used in the pre-submission reliability analysis. The repository is intentionally kept clean: no server credentials, private keys, dependency caches, raw licensed datasets, or model checkpoints are included.

## What Is Included

- `data/seed_level_ddi_core_results.csv`: seed-level DDI2013 results for the four core methods.
- `data/table2_three_seed_summary.csv`: three-seed means and standard deviations for the main DDI2013 results.
- `data/table5_conflict_proxy.csv`: sentence-level role-conflict proxy values.
- `data/figure2_plot_data.csv`: plotting data for the reliability and deployment figure.
- `data/examples/ddi_toy.tsv`: tiny synthetic TSV for parser checks.
- `codire/`: PyTorch/Transformers implementation for model training, swap construction, losses, metrics, and consistency evaluation.
- `configs/`: sanitized DDI2013 experiment configs for plain PubMedBERT, hard swap, SPO, full distillation, and the symmetric-pair baseline.
- `docs/DATA.md`: expected DDI2013 TSV schema and XML conversion notes.
- `docs/REPRODUCING.md`: end-to-end training and analysis commands.
- `figures/figure1_entity_role_exchange.*`: corrected Figure 1 assets.
- `figures/figure2_reliability_deployment_analysis.*`: Nature-style reliability/deployment figure.
- `figures/figure3_drugprot_stress_test.*`: DrugProt stress-test figure assets.
- `scripts/prepare_ddi2013_xml.py`: helper for converting DDI2013 XML files to marked-pair TSV.
- `scripts/analyze_ddi_consistency.py`: checkpoint-level Swap+/DER/conflict-proxy analysis.
- `scripts/bootstrap_swap_significance.py`: bootstrap CIs and paired sign tests for Swap+.
- `scripts/make_figure2_nature.py`: script for regenerating Figure 2.
- `scripts/figure1_print_wrapper.html`: minimal browser-print wrapper for exporting Figure 1 from SVG.

## Quick Start

Create a clean Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

For the full model workflow, prepare licensed DDI2013 data as described in `docs/DATA.md`, then run:

```bash
python -m codire.train --config configs/ddi_plain_pubmedbert_7ep.json
python -m codire.train --config configs/ddi_hard_swap_pubmedbert_7ep.json
python -m codire.train --config configs/ddi_spo_pubmedbert_7ep.json
python scripts/analyze_ddi_consistency.py --methods plain,hard_swap,spoeq --out-dir analysis/ddi_consistency
```

Regenerate Figure 2 from the included aggregate CSVs:

```bash
python scripts/make_figure2_nature.py
```

The regenerated files are written to `figures/figure2_reliability_deployment_analysis.{svg,pdf,png}`.

## Data Notes

The public biomedical relation extraction datasets used in the manuscript, including DDI2013 and DrugProt, are not redistributed here. Please obtain them from their official sources and follow their licenses. The repository includes derived aggregate results, plotting inputs, and the code needed to train/evaluate models after the licensed data are placed in the expected local layout.

## Review Status

This is a pre-submission repository draft. If the target venue requires double-anonymous review, do not publish this repository from an identifiable GitHub account during review. Use an anonymous supplementary archive instead, and make the GitHub repository public after anonymity is no longer required.

## Citation

Citation metadata is provided in `CITATION.cff`. Please update author and publication fields after the manuscript is accepted or publicly released.
