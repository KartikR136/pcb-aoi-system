# Sample data (synthetic)

A tiny, ready-to-run dataset so anyone can try the project without a camera or a PCB.

| Item | Details |
|---|---|
| `reference/golden.png` | the golden (known-good) board image |
| `images/` | 60 JPEG images: 20 good, 20 solder-bridge, 20 missing-part |
| `labels.csv` | ground truth and a fixed split: 30 dev, 30 test |
| `aoi_config.json` | ROIs already drawn, thresholds already tuned on the dev split |
| `results/report_test.txt` | the evaluation report produced from this data |

**These boards are computer-generated** (`scripts/make_synthetic.py`), not photographs of real PCBs.
The numbers here show that the software works. They say nothing about accuracy on real boards, and the
30-image test split is too small for a reliable percentage.

## Run it (from the repository root)

```bash
# evaluate on the held-out test split
python scripts/evaluate.py --config sample_data/aoi_config.json --images sample_data/images \
       --labels sample_data/labels.csv --split test --out sample_data/results --save-errors

# re-tune the thresholds on the dev split (add --write to save them)
python scripts/tune.py --config sample_data/aoi_config.json --images sample_data/images \
       --labels sample_data/labels.csv

# replay the images through the live loop with no hardware attached
python scripts/run_inspection.py --config sample_data/aoi_config.json \
       --camera folder:sample_data/images --dry-run --limit 10 --logs sample_data/logs
```

## Make a bigger synthetic set

```bash
python scripts/make_synthetic.py --out demo --per-class 100 --seed 7
```
