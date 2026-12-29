# When relative sensitivity misleads: diagnosing deep-learning dissolved oxygen models during estuarine hypoxia

The [revision directory](revision/) contains the scripts, model settings and aggregate results for the revised manuscript. It corresponds to the supplementary archive `05_Supplementary_data_and_code.zip`.

## Reproduce figures from the summaries

Download the repository and work in a fresh copy. Use Python with NumPy, pandas, Matplotlib and Times New Roman. See the [run guide](revision/README.txt) for tested versions, figure filenames and the data dictionary.

```bash
cd revision
python scripts/plots.py
python scripts/extended_plots.py
python scripts/graphical.py
```

The [19 CSV files](revision/results/) contain aggregate results (Data S1–S19). The [16 Python scripts](revision/scripts/) cover preprocessing, model training, inference, statistical analysis and plotting. Station settings are in [parameters.json](revision/parameters.json).

## Access and version information

Reproducing the full analysis requires authorized access to the monitoring records. The raw records, four-hour exports, revised hourly input tensors, individual predictions and trained weights are excluded. Run training only in a separate working copy because it replaces output files.

The notebooks and NPZ files at the repository root belong to an earlier exploratory analysis. They predate the revised quality screening and training-only seasonal adjustment and cannot reproduce the revised results.
