# Adversity profiles, sleep and respect in Korean students' mental health, 2018–2024

Analysis code only. No data or result files are included.

Data: Korea National Youth Rights Survey (2018–2024), available to registered users from Statistics Korea's Microdata Integrated Service (https://mdis.kostat.go.kr). Merge the annual files into one parquet file and set `DATA_PARQUET` to its path.

Run order: `00_audit_waves.py`, `01_analysis.py`, `02_figures.py` (Python 3; numpy, pandas, pyarrow, statsmodels, scikit-learn, matplotlib). `PROJECT_DIR` sets the output folder.
