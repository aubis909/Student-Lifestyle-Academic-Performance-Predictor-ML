# Student Lifestyle & Academic Performance Predictor

An interactive machine learning dashboard that estimates student marks and pass probability from lifestyle inputs. The primary demonstration uses **2,000 synthetic student profiles** generated with a fixed seed. An optional UCI mathematics mode provides a separate real-data comparison.

## Features

- Adjust study hours, sleep hours, attendance, screen time, social media time and stress in Streamlit.
- Predict marks on a 0–20 scale and estimate the probability of passing.
- Compare linear and random forest regression, plus logistic and random forest classification against simple baselines.
- Review cross-validation, held-out metrics, a confusion matrix and permutation feature importance.
- Regenerate the synthetic CSV and retrain models locally.

## Run locally

Use Python 3.11 or newer. From the project directory, run

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run

```bash
python -m pip install -r requirements.txt
python train.py --synthetic
python -m streamlit run app.py
```

Select **Synthetic lifestyle** in the dashboard. To regenerate the bundled CSV, run `python generate_synthetic.py`. The app can also train in memory when a local model bundle is absent. Load only model files you created or trust.

## Synthetic dataset

The file `data/student_lifestyle_synthetic.csv` contains 2,000 simulated profiles.

| Field | Meaning |
| --- | --- |
| `study_hours` | Daily study hours |
| `sleep_hours` | Sleep hours per night |
| `attendance` | Attendance percentage |
| `screen_hours` | Daily total screen hours |
| `social_hours` | Daily social media hours, included in screen time |
| `stress_level` | Stress rating from 1 to 5 |
| `marks` | Simulated final grade from 0 to 20 |

The generator in `predictor/synthetic.py` uses bounded distributions, assumed relationships and random noise. The fixed seed makes the generated records reproducible.

## Model evaluation

The synthetic dataset is split into 1,600 training records and 400 held-out records. Five-fold cross-validation on the training split selects the regression model by MAE and the classifier by balanced accuracy. A pass means at least 10/20.

| Selected synthetic model | Held-out result |
| --- | --- |
| Linear regression | 1.78 MAE, 2.21 RMSE |
| Mean grade baseline | 2.14 MAE |
| Random forest classifier | 0.70 balanced accuracy, 0.76 ROC AUC |
| Majority classifier baseline | 0.50 balanced accuracy |

See `artifacts/synthetic_metrics.json` for all comparisons. Run `python train.py --synthetic` to refresh these results. Results may vary with library versions.

## Limitations

The synthetic relationships are assumptions. These results measure how well models learn the simulation and provide no evidence of real-world predictive accuracy. The displayed probabilities are uncalibrated. Real student data and independent validation would be needed before practical use. Avoid using the tool for admissions, grading or other high-stakes decisions.

## Optional UCI comparison

The dashboard also offers a separate model trained on 395 mathematics records from the UCI Student Performance dataset. This mode uses study time, past failures, absences, activities, free time and social outings. It excludes earlier grades. Run `python train.py` to regenerate its model and `artifacts/metrics.json`.

The UCI records come from two Portuguese secondary schools. Absence timing is unclear and results may not generalize to other schools. The selected grade model achieved 3.07 MAE on 79 held-out records. Classification was weak at 0.61 balanced accuracy and 0.58 ROC AUC.

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original mathematics subset is bundled as `data/student-mat.csv`.

## Tests

```bash
python -m unittest discover -s tests -v
```
