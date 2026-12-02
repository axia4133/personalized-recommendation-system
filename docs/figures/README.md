# Documentation figures

`confirmation.png`/`.svg` summarize the four frozen 2022 NDCG@20 scores.
`ablations.png`/`.svg` show all three seeds for five matched retrained 2020
validation recipes. Bars in the ablation figure are arithmetic means; individual
points are seeds, not confidence intervals. The cohorts are different, so the
two figures do not constitute a controlled before/after improvement.

Both read only [the committed comparison CSV](../../experiments/research/2026-11-28-v1/comparison.csv).
No local weights, database, or predictions are needed. The [provenance record](provenance.json)
contains source/figure SHA-256 values and plotting versions. PNGs support README
rendering; SVGs provide scalable export. Text descriptions and exact values are
in [the results guide](../results.md).

Rebuild in a separate optional plotting environment:

```bash
python3 -m venv /tmp/recsys-docs-venv
/tmp/recsys-docs-venv/bin/python -m pip install matplotlib==3.11.2 numpy==2.5.5
MPLCONFIGDIR=/tmp/recsys-matplotlib /tmp/recsys-docs-venv/bin/python docs/build_figures.py
python docs/verify_documentation.py
```

This optional environment is separate from the frozen model/API locks.
The recorded rendering used Python 3.14; exact image bytes can vary across
plotting backends/fonts/platforms, while plotted values must remain the same.
The script overwrites these derived figures and their manifest, never the
underlying experiment records.
