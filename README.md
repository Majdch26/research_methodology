# Do We Need 94 Features ? Predicting Eyewitness Accuracy from the Voice with a Minimal Model

Project for the **Research Methodology** course, Université Jean Monnet, Saint-Étienne (Dr. Mirco Soderi).

**Authors :** Majd Chamas, Mounia Hihoud

---

## Overview

This repository contains our paper, our slides and the code of our experiments. We start from the paper of Gustafsson, Lachmann and Laukka (2025), which predicts if an eyewitness statement is correct or incorrect from the voice only, using 94 acoustic features. Their own analysis shows that only a few of these features carry most of the information, mainly pauses, loudness and formant amplitude. So we test if a model with only 3 or 6 features can reach the same performance as the full model.

**Short answer : yes.** With a logistic regression tested on witnesses it has never heard, 3 features reach an AUC of 0.640 and 6 features reach 0.644, against 0.637 for all 94 features.

## Original paper

> P. U. Gustafsson, T. Lachmann and P. Laukka. **Machine Learning Predicts Accuracy in Eyewitnesses' Voices.** *Journal of Nonverbal Behavior*, 49(1), 155–169, 2025.
> https://doi.org/10.1007/s10919-024-00474-9

51 participants watched a staged crime video and then answered free recall and cued recall questions. Their answers were split into 3,337 statements, each one labelled as correct or incorrect, and each statement is described by 94 acoustic features (88 eGeMAPS features from openSMILE and 6 pause features). The authors train support vector machines with 5-fold cross-validation and obtain an AUC between 0.62 and 0.71, depending on the type of recall.

## Research question

> **Can a minimal model with only 3 to 6 acoustic features reach the same AUC as the full model with all 94 features ?**

We say that a small set reaches "the same AUC" if it loses less than **0.02** of AUC compared to the full model, which is the standard deviation of the AUC across folds reported in the original paper. The loss is tested with a one-sided 95 % bootstrap interval over witnesses.

## Data

The data was published by the authors on OSF : **https://osf.io/emdj9/**

We use the file `master_functionals_new_features.csv` :

- 3,337 rows, one per statement
- 94 acoustic features (pitch, loudness, voice quality, formants, spectral features, rhythm and pauses)
- `accuracy` : the label, 1 = correct (2,555 statements, 76.6 %), 0 = incorrect (782 statements)
- `participant` : the witness ID (51 witnesses, between 37 and 112 statements each)
- `free_cued_recall` : the type of recall. Code 2 is cued recall (2,760 statements), codes 1 and 3 are free recall (577 statements, the number given in the paper)

The CSV file is not included in this repository because it belongs to the authors of the original study. Download it from OSF and put it next to the notebook.

## What we did

**Preprocessing.** Like in the original paper, every feature is standardised inside each witness, because some people always speak louder or slower than others. A value of +1 means "one standard deviation above what this person usually does". This step does not use the labels.

**Feature sets.** All the sets were fixed before running any experiment, using the feature rankings of the original paper :

| Set | Features |
|---|---|
| F94 | all 94 features (reference) |
| F6 | the 6 features in the top 10 of the three importance analyses of the paper |
| F3 | the 3 features in the top 3 of two of the three analyses : `CumPauseLength`, `F2amplitudeLogRelF0_sma3nz_amean`, `loudness_sma3_pctlrange0-2` |
| P6 | the 6 pause features |

F6 adds `F3frequency_sma3nz_amean`, `spectralFluxV_sma3nz_amean` and `F1amplitudeLogRelF0_sma3nz_stddevNorm` to F3.

**Cross-validation.** We use 5 folds, with two ways of splitting the data :

- **by statement**, like in the original paper : the same witness can be in the training and the test set ;
- **by witness** : all the statements of one witness stay in the same fold, so the model is always tested on people it has never heard. This is closer to a real use.

Each cross-validation is repeated 5 times with different splits, and all the models and feature sets use the same folds, so the comparisons are paired.

**Models.** All models come from scikit-learn :

- Logistic regression (L2 penalty, C in {0.001, 0.01, 0.1, 1, 10}), our main model
- SVM with an RBF kernel (C in {0.1, 1, 10}), the model of the original paper
- Random forest with 500 trees

Hyperparameters are tuned with an inner 3-fold cross-validation inside each training fold (nested cross-validation), so the test fold is never used for tuning. Classes are weighted because of the imbalance.

**Experiments (in the order of the notebook) :**

1. Load and describe the data, standardise the features inside each witness.
2. Compare F94 with the small sets using logistic regression, split by statement and by witness.
3. Compute the loss of AUC (F94 minus small set) with a 95 % confidence interval, using a bootstrap over witnesses.
4. Compare our chosen sets with 100 random sets of 3 or 6 features, and with 3 or 6 features selected by a Lasso regression inside each training fold. This checks that our sets are not good only because they were taken from rankings computed on the same data.
5. Check that the models are better than chance with a permutation test (labels shuffled inside each witness, alpha = 0.05).
6. Repeat the comparison with the SVM and the random forest.
7. Run F94 and F6 with the SVM on free recall and cued recall separately, and check that we get results close to the original paper.
8. Save all the results and the chart.

**Settings** (at the top of the notebook) :

| Parameter | Value | Meaning |
|---|---|---|
| `N_REPEATS` | 5 | repetitions of each cross-validation |
| `N_BOOT` | 2000 | bootstrap samples for the confidence interval |
| `N_RANDOM` | 100 | random feature sets in experiment 4 |
| `N_PERM` | 1000 | permutations for the test against chance |
| `MARGIN` | 0.02 | maximum loss of AUC to say "same AUC" |
| `SEED` | 42 | random seed, so the results can be reproduced |

## Results

**Mean AUC** (5 repetitions of 5-fold cross-validation). Delta is the loss of AUC compared to F94 for the logistic regression, with the upper bound of its 95 % interval. A set reaches the same AUC when this bound is below 0.02.

| Split | Set | Log. reg. | SVM | Random forest | Delta (upper bound) | Same AUC ? |
|---|---|---|---|---|---|---|
| by statement | F94 | 0.639 | 0.633 | 0.643 | – | – |
| by statement | F6 | 0.643 | 0.630 | 0.606 | -0.004 (0.003) | yes |
| by statement | F3 | 0.638 | 0.635 | 0.596 | 0.001 (0.009) | yes |
| by statement | P6 | 0.530 | 0.528 | 0.535 | 0.109 (0.133) | no |
| by witness | F94 | 0.637 | 0.626 | 0.627 | – | – |
| by witness | F6 | 0.644 | 0.628 | 0.591 | -0.005 (0.002) | yes |
| by witness | F3 | 0.640 | 0.633 | 0.568 | 0.000 (0.007) | yes |
| by witness | P6 | 0.533 | 0.525 | 0.517 | 0.106 (0.133) | no |

![AUC of each feature set](results/auc_by_feature_set.png)

**Chosen vs random vs Lasso** (logistic regression, split by witness) :

| Feature set | k = 3 | k = 6 |
|---|---|---|
| Chosen from the paper (F3, F6) | 0.640 | 0.644 |
| Selected by Lasso in each fold | 0.628 | 0.630 |
| Random, median of 100 sets | 0.575 | 0.609 |
| Random, 95th percentile | 0.621 | 0.625 |

**Better than chance.** The permutation test gives p = 0.001 for F94, F6 and F3, which is the smallest possible value with 1,000 permutations.

**Free and cued recall** (SVM, split by statement) : F94 = 0.702 and F6 = 0.741 on free recall, F94 = 0.608 and F6 = 0.603 on cued recall. With all 94 features we get 0.633 on all statements, close to the 0.64 of the original paper.

**What it means :**

- 3 or 6 features reach the same AUC as 94 with the logistic regression and the SVM, also on witnesses the model has never heard.
- The chosen sets beat 100 % of the random sets. The sets selected by the Lasso on the training data only are about 0.01 lower, but still within 0.01 of the full model.
- The pauses alone (P6) are not enough, the information comes from the pauses combined with loudness and formant amplitude.
- The random forest needs more features, and loses between 0.036 and 0.059 of AUC with the small sets.

All the details are in the paper (`report/report.pdf`).

## Repository structure

```
.
├── experiments.ipynb          # all the experiments, one section per step
├── results/
│   ├── results.txt            # all the numbers in text form
│   ├── results.json           # the same numbers in JSON
│   ├── results_summary.csv    # summary table
│   └── auc_by_feature_set.png # chart used in the paper and the slides
├── report/
│   ├── main.tex               # LaTeX source of the paper
│   ├── report.pdf             # compiled paper
│   └── overleaf_project.zip   # Overleaf project exported as a ZIP
├── slides/                    # LaTeX (Beamer) source and PDF of the presentation
└── README.md
```

## How to run

We used Python 3 and Jupyter Notebook. The libraries are pandas, numpy, scikit-learn and matplotlib :

```
pip install pandas numpy scikit-learn matplotlib notebook
```

scikit-learn 1.8 or later is needed, because the Lasso selection uses `LogisticRegression(l1_ratio=1, ...)`.

1. Download `master_functionals_new_features.csv` from OSF and put it in the same folder as `experiments.ipynb`.
2. Open the notebook with `jupyter notebook experiments.ipynb` and run all the cells from top to bottom (Kernel > Restart & Run All).
3. The notebook writes `results.txt`, `results.json`, `results_summary.csv` and `auc_by_feature_set.png` in the same folder. The seed is fixed, so you get the same numbers as in the paper.

The full run takes a while (more than one hour on a laptop), mostly because of the 100 random sets and the 1,000 permutations. To test that everything works, you can lower `N_RANDOM` and `N_PERM` at the top of the notebook first.

The paper and the slides are written in LaTeX on Overleaf. To compile the paper again, upload `report/overleaf_project.zip` to Overleaf (New Project > Upload Project) and compile with pdfLaTeX.

## References

- P. U. Gustafsson, T. Lachmann and P. Laukka. Machine learning predicts accuracy in eyewitnesses' voices. *Journal of Nonverbal Behavior*, 49(1), 155–169, 2025.
- Data and code of the original study : https://osf.io/emdj9/
- F. Eyben et al. The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2), 190–202, 2016.
- F. Pedregosa et al. Scikit-learn : Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830, 2011.
