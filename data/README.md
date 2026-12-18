# Data

The datasets are not stored in this repository. Download them from Hugging Face and save them under the names below. `src/sasc_run.py` checks each file's size before a run starts.

| File | Source | Rows | Size (bytes) |
|---|---|---|---|
| `persius_train.parquet` | [Persius/imr-appeals](https://huggingface.co/datasets/Persius/imr-appeals), train split | 64,067 | 79,888,366 |
| `persius_test.parquet` | Persius/imr-appeals, test split | | 12,689,124 |
| `housing.parquet` | [gydou/DeonticBench](https://huggingface.co/datasets/gydou/DeonticBench), housing config, whole split | 5,314 | 28,909,596 |

If a downloaded file has a different size, the dataset has changed since these runs, and the results may not match exactly.

## Files in this folder

* `housing_group_split.csv` assigns every housing case to a part (`sel`, `train`, or `test`). Cases that share a question always fall in the same part, so no test question appears in training.
* `underwriting/snorkel_cases.json` holds the 65 underwriting cases built from [snorkelai/Multi-Turn-Insurance-Underwriting](https://huggingface.co/datasets/snorkelai/Multi-Turn-Insurance-Underwriting). Each case gives the insurer's written guidelines, the company facts, and the size limit for its industry.
* `underwriting/snorkel_answers.json` holds the reference answers. They follow from the guidelines and agree with the dataset's expert answers in all 61 cases where both exist.

## Preparation notes

* **Health appeals.** Cases whose text states the outcome are removed by a fixed text filter, and duplicates are dropped. The eight most similar past appeals come from the training split only.
* **Housing law.** Statute text is cut at 24,000 characters, which shortens 66 of the 750 test cases.
* **Underwriting.** The 380 conversations in the public release repeat 80 distinct tasks. Fifteen tasks lacked enough information to settle the question and were left out.
