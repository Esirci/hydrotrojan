# HydroTrojan

Hardware Trojan (HT) attacks on the C-Town water network: closed-loop simulation and AEED detection. Attacks: [scenarios.md](scenarios.md). Recorded runs and results: [data/sim](data/sim).

## Setup

Python 3.12. From the repo root:

```
pip install epyt epyt-flow numpy pandas scikit-learn tensorflow keras
mkdir -p data/net
python -c "from epyt_flow.data.networks import load_ctown; load_ctown(download_dir='data/net')"
```

The last line downloads `data/net/CTOWN.INP` (SHA-256 `9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e`).

## Run

From the repo root:

```
python src/attacks.py      # HT runs           -> data/sim/a*.csv, conceal_*.csv
python src/detector.py     # AEED on the runs  -> data/sim/detection_results.csv, concealment_comparison.csv
python src/source_cap.py   # level-sensor HTs  -> data/sim/*_sourcecap.csv, sourcecap_results.csv
python src/baseline_repro.py  # AEED port check on BATADAL (AUC, F1) -> data/sim/baseline_repro.csv
```

`baseline_repro.py` needs the BATADAL data (www.batadal.net) at `data/raw/BATADAL_dataset03.csv`, `data/raw/BATADAL_dataset04.csv` and `data/raw/test/BATADAL_test_dataset.csv`.

- AEED is trained on `data/sim/baseline_long.csv` (included). `detector.py` alone scores the included runs and needs no network file.
- Runs are deterministic and overwrite the included files with the same values.

## Citation

If you use this code or data, please cite the paper ([CITATION.cff](CITATION.cff)). License: MIT.
