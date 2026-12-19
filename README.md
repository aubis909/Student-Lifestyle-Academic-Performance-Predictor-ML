# Student Performance Lab

A compact machine learning project that estimates student grades and pass probability. The Streamlit app includes interactive profiles, model comparisons and feature importance. Choose between real UCI mathematics records and a clearly labeled synthetic lifestyle simulation.

## Run locally

Use Python 3.11 or newer. From the project directory, run

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run

```bash
python -m pip install -r requirements.txt
python train.py
python train.py --synthetic
python -m streamlit run app.py
```

The app also trains in memory if the local model file is absent. Running `train.py` saves the model and refreshes `artifacts/metrics.json`. Retrain after changing dependency versions. Load only model files you created or trust.

## Synthetic lifestyle dataset

`data/student_lifestyle_synthetic.csv` contains 2,000 simulated profiles. Its fields are listed below.

| Field | Meaning |
| --- | --- |
| `study_hours` | Daily study hours |
| `sleep_hours` | Sleep hours per night |
| `attendance` | Attendance percentage |
| `screen_hours` | Daily total screen hours |
| `social_hours` | Daily social media hours, included in screen time |
| `stress_level` | Ordinal stress rating from 1 to 5 |
| `marks` | Simulated final grade from 0 to 20 |

Regenerate the CSV with `python generate_synthetic.py`. The generator in `predictor/synthetic.py` uses a fixed seed, bounded distributions, assumed relationships and random noise. The assumptions are illustrative and do not come from measured student outcomes.

Run `python train.py --synthetic` to refresh `artifacts/synthetic_metrics.json` and the local synthetic model bundle. The dashboard's Synthetic lifestyle option uses this model. Evaluation on simulated records measures how well the model learns the generator. It provides no evidence of real-world predictive accuracy.

The synthetic and UCI datasets have separate feature sets and models. Their results should not be combined.

## Approach

- Use the 395-record mathematics subset of the UCI Student Performance dataset.
- Predict the final grade (0–20) and separately classify a pass as a grade of at least 10.
- Use study time, past failures, recorded absences, extracurricular participation, free time and social outings. Earlier grades and demographic fields are excluded.
- Compare linear regression and random forest against a mean baseline. Compare logistic regression and random forest against a majority baseline.
- Reserve 20% of records for testing. Select models using five-fold cross-validation on the training portion, with MAE for grades and balanced accuracy for classification. Scaling for linear models is fitted within each training fold.
- Report held-out MAE, RMSE, accuracy, balanced accuracy, ROC AUC and a confusion matrix. Estimate grade feature importance by shuffling held-out features.

## Results

With the fixed split and seed in `predictor/model.py`, the selected random forest achieved **3.07 MAE** on 79 held-out grades, compared with **3.32** for the mean baseline. The selected classifier achieved **0.61 balanced accuracy** and **0.58 ROC AUC**. Its ordinary accuracy was **0.65**, below the majority baseline of **0.67**. Classification is therefore weak and the displayed probability is not calibrated.

See `artifacts/metrics.json` for all comparisons. Results may vary with library versions.

## Limitations

The data comes from two Portuguese secondary schools and may not generalize to other populations. The dataset does not establish when absences were recorded, so their availability at prediction time must be checked. Feature importance describes model dependence and does not establish causation. This is an educational demonstration and should not be used for admissions, grading or other high-stakes decisions.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Data attribution

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled `data/student-mat.csv` is the original mathematics subset. The training code selects and encodes a subset of its columns.
