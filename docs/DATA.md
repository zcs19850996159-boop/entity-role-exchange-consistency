# Data Preparation

This repository does not redistribute DDI2013, DrugProt, ChemProt, or AIMed.
Download each dataset from its official source and follow its license.

## DDI2013 TSV Schema

Training and evaluation scripts expect tab-separated files at:

```text
data/ddi/train.tsv
data/ddi/dev.tsv
data/ddi/test.tsv
```

Required columns:

```text
id    text    label
```

Recommended columns:

```text
id    sentence_id    text    label    direction
```

The `text` field must contain one marked candidate pair:

```text
<e1>warfarin</e1> exposure increased after coadministration with <e2>amiodarone</e2>.
```

Supported DDI labels:

```text
DDI-false
DDI-effect
DDI-mechanism
DDI-advise
DDI-int
```

Supported marker-order direction labels:

```text
none
E1_to_E2
E2_to_E1
```

For DDI2013, marker-order direction is a representational consistency label, not a native pharmacological causal-direction annotation. If the `direction` column is absent and `direction_mode` is set to `entity_order`, positive examples default to `E1_to_E2` in the original marked view and are flipped automatically for swapped companion inputs.

## XML Conversion Helper

If you have DDI2013 XML files, convert each split with:

```bash
python scripts/prepare_ddi2013_xml.py --input /path/to/ddi/train_xml --output data/ddi/train.tsv
python scripts/prepare_ddi2013_xml.py --input /path/to/ddi/dev_xml --output data/ddi/dev.tsv
python scripts/prepare_ddi2013_xml.py --input /path/to/ddi/test_xml --output data/ddi/test.tsv
```

The converter assigns `E1` and `E2` by surface order in each sentence-level candidate-pair instance.

## Toy File

`data/examples/ddi_toy.tsv` is a tiny synthetic file for checking parsers and CLI wiring. It is not used for the manuscript results.
