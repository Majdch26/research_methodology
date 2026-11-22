# Predicting Eyewitness Accuracy from the Voice: Can a Minimal Model Do as Well?

Project for the **Research Methodology** course at Université Jean Monnet, Saint-Étienne (instructor: Dr. Mirco Soderi).

**Authors:** Majd Chamas, Mounia Hihoud

---

## About this project

This repository has the work for our Research Methodology project. The project has two parts:

1. **A review of a published paper.** We read the paper, summarize its research question, methodology and results, and then assess it as reviewers (strengths, weaknesses, reproducibility).
2. **A small follow-up study.** We use the authors' public data to answer our own research question, which builds on what the paper found.

The deliverables are a report written in LaTeX and a short presentation (3 slides, 3 minutes).

## The reviewed paper

> P. U. Gustafsson, T. Lachmann and P. Laukka. **Machine Learning Predicts Accuracy in Eyewitnesses' Voices.** *Journal of Nonverbal Behavior*, 49, 155–169, 2025.
> DOI: [10.1007/s10919-024-00474-9](https://doi.org/10.1007/s10919-024-00474-9)

Honest eyewitnesses can still be wrong, and people (police, jurors, lay persons) are close to chance when they try to tell a correct statement from an incorrect one. Earlier studies found that correct statements tend to be said louder and with shorter pauses, but they only compared averages. They did not predict whether one new statement is correct.

The authors try to make this prediction with machine learning. They:

- recorded 51 participants who watched a staged crime video and then answered free recall and cued recall questions,
- split the answers into 3,337 statements, each labelled as correct or incorrect,
- described each statement with 94 acoustic features (the eGeMAPS set from openSMILE, plus 6 pause features),
- trained support vector machines (SVM) with grid search and 5-fold cross-validation,
- measured performance with the area under the ROC curve (AUC), and used permutation importance and Lasso logistic regression to see which features matter most.

**Main results:** the classifiers are above chance, with AUC between about 0.62 and 0.71 depending on the type of recall. Loudness and pause length are the most useful cues: louder speech goes with correct statements, and longer pauses with incorrect ones.

## Our research question

The full model uses 94 features, but only a few of them seem to carry most of the information. So we ask:

> **Can a minimal model with only 3 to 6 acoustic features (for example pause length, loudness and F2 amplitude) reach the same AUC as the full model with all 94 features?**

A smaller model would be simpler, faster to compute and much easier to interpret, which matters if this kind of tool were ever used in a legal setting.

Our plan:

1. Reproduce the full 94-feature baseline and check that we get an AUC close to the one reported in the paper.
2. Build small feature sets (3, 4, 5 and 6 features), chosen in advance from the feature ranking in the paper, or selected inside the cross-validation folds so that the result is not inflated.
3. Compare each small model with the full model using the same classifier, the same cross-validation and the same metric (AUC).
4. Check whether the result still holds with other classifiers (logistic regression, random forest) and with a cross-validation that keeps all the statements of one witness in the same fold.

## Dataset

The data is shared by the authors on OSF: **https://osf.io/emdj9/**

The raw voice recordings are not public for ethical reasons, but the extracted features are. The files are:

| File | Content |
|---|---|
| `master_functionals_new_features.csv` | **Main file.** 3,337 rows (one per statement), with the 94 features used in the paper. |
| `master_functionals.csv` | Same table without the 6 pause features (88 eGeMAPS features). |
| `master_low_level.csv` | Only a Git LFS pointer (the real file is about 540 MB). We do not need it. |

Main columns in `master_functionals_new_features.csv`:

- **Acoustic features (94):** pitch (`F0semitone...`), loudness (`loudness_sma3_...`, `equivalentSoundLevel_dBp`), voice quality (jitter, shimmer, HNR), formants F1 to F3 (frequency, bandwidth, amplitude), spectral features (MFCC 1 to 4, alpha ratio, Hammarberg index, slopes), rhythm (voiced and unvoiced segment lengths) and pauses (`CumPauseLength`, `MeanPauseSegmentLength`, `PausesAbove0.5Sec` ... `PausesAbove2Sec`).
- **`accuracy`:** the label, 1 = correct (2,555 statements, 76.6%) and 0 = incorrect (782 statements).
- **`participant`:** witness ID, 51 witnesses with 37 to 112 statements each.
- **`free_cued_recall`:** type of recall (codes 1, 2 and 3, not documented in the files).
- **`confidence_level`** (0 to 100) and **`confidence_type`:** missing for 915 rows, not used as features.
- Other columns (`filename`, `statement`, `study`, `session`, index columns) are information only.

The classes are unbalanced (about 3 correct statements for 1 incorrect), which is one reason why AUC is used instead of accuracy.

To run the code, download the CSV files from OSF and put them in the `data/` folder.

## Repository structure

```
.
├── data/          # CSV files from OSF (download them yourself, see above)
├── notebooks/     # Jupyter notebooks for exploration and experiments
├── src/           # Python scripts (preprocessing, models, evaluation)
├── results/       # Tables and figures produced by the experiments
├── report/        # LaTeX source of the report and the final PDF
├── slides/        # The 3-slide presentation
└── README.md
```

## Requirements

The experiments use Python 3 with:

- pandas, numpy
- scikit-learn
- matplotlib

```
pip install pandas numpy scikit-learn matplotlib
```

## References

- P. U. Gustafsson, T. Lachmann and P. Laukka. Machine learning predicts accuracy in eyewitnesses' voices. *Journal of Nonverbal Behavior*, 49, 155–169, 2025. https://doi.org/10.1007/s10919-024-00474-9
- Data and code of the original study: https://osf.io/emdj9/
- F. Eyben et al. The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2), 190–202, 2016.

## Acknowledgements

The data and the original analysis belong to Gustafsson, Lachmann and Laukka. This repository is a student project made for a course, and it is not linked to the authors.
