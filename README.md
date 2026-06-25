# Entity-Role Exchange Consistency

Reproducibility materials for **Entity-Role Exchange Consistency for Reliable Biomedical Knowledge Extraction**.

This repository contains the result tables, figure-generation scripts, and submission-ready figures used in the pre-submission reliability analysis. The repository is intentionally kept clean: no server credentials, private keys, dependency caches, or temporary manuscript-editing files are included.

## What Is Included

- `data/seed_level_ddi_core_results.csv`: seed-level DDI2013 results for the four core methods.
- `data/table2_three_seed_summary.csv`: three-seed means and standard deviations for the main DDI2013 results.
- `data/table5_conflict_proxy.csv`: sentence-level role-conflict proxy values.
- `data/figure2_plot_data.csv`: plotting data for the reliability and deployment figure.
- `figures/figure1_entity_role_exchange.*`: corrected Figure 1 assets.
- `figures/figure2_reliability_deployment_analysis.*`: Nature-style reliability/deployment figure.
- `figures/figure3_drugprot_stress_test.*`: DrugProt stress-test figure assets.
- `scripts/make_figure2_nature.py`: script for regenerating Figure 2.
- `scripts/figure1_print_wrapper.html`: minimal browser-print wrapper for exporting Figure 1 from SVG.

## Quick Start

Create a clean Python environment and install the plotting dependency:

```bash
pip install -r requirements.txt
```

Regenerate Figure 2:

```bash
python scripts/make_figure2_nature.py
```

The regenerated files are written to `figures/figure2_reliability_deployment_analysis.{svg,pdf,png}`.

## Data Notes

The public biomedical relation extraction datasets used in the manuscript, including DDI2013 and DrugProt, are not redistributed here. Please obtain them from their official sources and follow their licenses. This repository currently includes only derived aggregate results and plotting inputs.

## Review Status

This is a pre-submission repository draft. If the target venue requires double-anonymous review, do not publish this repository from an identifiable GitHub account during review. Use an anonymous supplementary archive instead, and make the GitHub repository public after anonymity is no longer required.

## Citation

Citation metadata is provided in `CITATION.cff`. Please update author and publication fields after the manuscript is accepted or publicly released.
