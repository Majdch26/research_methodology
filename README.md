# Do We Need 94 Features? Predicting Eyewitness Accuracy from the Voice with a Minimal Model

Project for the **Research Methodology** course, Université Jean Monnet, Saint-Étienne (Dr. Mirco Soderi).

**Authors:** Majd Chamas, [Partner name]

---

## Overview

This repository contains our report and the code of our experiments. We start from the paper of Gustafsson, Lachmann and Laukka (2025), which predicts if an eyewitness statement is correct or incorrect from the voice only, using 94 acoustic features. Their own analysis shows that only a few of these features carry most of the information, mainly pauses and loudness. So we test if a model with only 3 or 6 features can reach the same performance as the full model.

## Original paper

> P. U. Gustafsson, T. Lachmann and P. Laukka. **Machine Learning Predicts Accuracy in Eyewitnesses' Voices.** *Journal of Nonverbal Behavior*, 49, 155–169, 2025.
> https://doi.org/10.1007/s10919-024-00474-9

51 participants watched a staged crime video and then answered free recall and cued recall questions. Their answers were split into 3,337 statements, each one labelled as correct or incorrect, and each statement is described by 94 acoustic features (88 eGeMAPS features from openSMILE and 6 pause features). The authors train support vector machines with 5-fold cross-validation and obtain an AUC between 0.62 and 0.71, depending on the type of recall.

## Research question

> **Can a minimal model with only 3 to 6 acoustic features reach the same AUC as the full model with all 94 features?**

We say that a small set reaches "the same AUC" if it loses less than **0.02** of AUC compared to the full model, which is the standard deviation of the AUC across folds reported in the original paper. The loss is tested with a one-sided 95% bootstrap interval.

## Data

The data was published by the authors on OSF: **https://osf.io/emdj9/**

We use the file `master_functionals_new_features.csv`:

- 3,337 rows, one per statement
- 94 acoustic features (pitch, loudness, voice quality, formants, spectral features, rhythm and pauses)
- `accuracy`: the label, 1 = correct (2,555 statements, 76.6%), 0 = incorrect (782 statements)
- `participant`: the witness ID (51 witnesses, between 37 and 112 statements each)
- `free_cued_recall`: the type of recall. Code 2 is cued recall (2,760 statements), codes 1 and 3 are free recall (577 statements, the number given in the paper)

The CSV file is not included in this repository. Download it from OSF and put it next to the notebook.

## What we did

**Preprocessing.** Like in the original paper, every feature is standardised inside each witness, because some people always speak louder or slower than others. A value of +1 means "one standard deviation above what this person usually does".

**Feature sets.** All the sets were fixed before running any experiment, using the feature rankings of the original paper:

| Set | Features |
|---|---|
| F94 | all 94 features (reference) |
| F6 | the 6 features in the top 10 of the three importance analyses of the paper |
| F3 | the 3 features in the top 3 of two of the three analyses: `CumPauseLength`, `F2amplitudeLogRelF0_sma3nz_amean`, `loudness_sma3_pctlrange0-2` |
| P6 | the 6 pause features |

F6 adds `F3frequency_sma3nz_amean`, `spectralFluxV_sma3nz_amean` and `F1amplitudeLogRelF0_sma3nz_stddevNorm` to F3.

**Cross-validation.** We use 5 folds, with two ways of splitting the data:

- **by statement**, like in the original paper: the same witness can be in the training and the test set;
- **by witness**: all the statements of one witness stay in the same fold, so the model is always tested on people it has never heard. This is closer to a real use.

Each cross-validation is repeated several times with different splits, and all the models and feature sets use the same folds, so the comparisons are paired.

**Models.** Logistic regression (L2, our main model), SVM (the model of the original paper, linear or RBF kernel) and random forest (500 trees). Hyperparameters are tuned with an inner 3-fold cross-validation inside each training fold (nested cross-validation), and classes are weighted because of the imbalance.

**Experiments (in the order of the notebook):**

1. Load and describe the data.
2. Compare F94 with the small sets using logistic regression, split by statement and by witness.
3. Compute the loss of AUC (F94 minus small set) with a 95% confidence interval, using a bootstrap over witnesses.
4. Compare our chosen sets with random sets of 3 or 6 features, and with 3 or 6 features selected by a Lasso regression inside each training fold. This checks that our sets are not good only because they were taken from rankings computed on the same data.
5. Check that the models are better than chance with a permutation test (labels shuffled inside each witness, alpha = 0.05).
6. Repeat the comparison with the SVM and the random forest.
7. Run F94 and F6 on free recall and cued recall separately, and check that we get results close to the original paper.
8. Save all the results and the chart.

**Settings** (at the top of the notebook):

| Parameter | Value | Meaning |
|---|---|---|
| `N_REPEATS` | 10 | repetitions of each cross-validation |
| `N_BOOT` | 2000 | bootstrap samples for the confidence interval |
| `N_RANDOM` | 100 | random feature sets in experiment 4 |
| `N_PERM` | 1000 | permutations for the test against chance |
| `MARGIN` | 0.02 | maximum loss of AUC to say "same AUC" |
| `SEED` | 42 | random seed, so the results can be reproduced |

## Results

[To be completed with the final numbers: AUC of each feature set, loss of AUC with its confidence interval, and the answer to the research question.]

## Repository structure

```
.
├── experiments.ipynb          # all the experiments, one section per step
├── results/
│   ├── results.txt            # all the numbers in text form
│   ├── results.json           # the same numbers in JSON
│   ├── results_summary.csv    # summary table
│   └── auc_by_feature_set.png # chart used in the report and slides
├── report/
│   ├── main.tex               # LaTeX source of the report
│   └── report.pdf             # compiled report
├── slides/                    # 3-slide presentation
└── README.md
```

## How to run

Requirements: Python 3 with pandas, numpy, scikit-learn and matplotlib.

```
pip install pandas numpy scikit-learn matplotlib
```

1. Download `master_functionals_new_features.csv` from OSF and put it in the same folder as `experiments.ipynb`.
2. Open the notebook in Jupyter or Google Colab and run all the cells from top to bottom.
3. For a short test run (about 5 to 10 minutes), set `QUICK = True` in the first code cell. For the final results, keep `QUICK = False`. The full run takes about 1 to 2 hours on a laptop and about 3 hours on free Colab.

## References

- P. U. Gustafsson, T. Lachmann and P. Laukka. Machine learning predicts accuracy in eyewitnesses' voices. *Journal of Nonverbal Behavior*, 49, 155–169, 2025.
- Data and code of the original study: https://osf.io/emdj9/
- F. Eyben et al. The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2), 190–202, 2016.
