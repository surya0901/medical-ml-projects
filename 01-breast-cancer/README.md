# 1. Breast cancer prediction

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/01-breast-cancer/breast_cancer.ipynb)

![confusion matrices for both models](results.png)

**The problem.** Given 30 measurements of the cell nuclei in a tumour sample, say whether the tumour is malignant or benign.

**The data.** [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) from the UCI Machine Learning Repository, CC BY 4.0. 569 samples, 212 malignant and 357 benign. It ships with scikit-learn, so there is nothing to download. I held out 20% (114 samples) that the models never saw.

**The models.** A logistic regression and a random forest, both with default settings apart from `max_iter=5000` on the logistic regression.

**The score.**

| | accuracy | recall on malignant | malignant called benign |
|---|---|---|---|
| Logistic regression | 95.6% | 90.7% | 4 of 43 |
| Random forest | 96.5% | 93.0% | 3 of 43 |

**Which one I'd trust.** Neither, yet. Accuracy looks great on both, but the number that matters here is the top right box of each matrix: malignant tumours the model called benign. A missed cancer is the worst mistake this model can make, and both still miss 3 or 4 out of 43. The random forest is slightly ahead, but the gap is a single patient on a test set of 114, which is not enough to call a winner. If I had to pick I would take the logistic regression, because I can read its coefficients and move its decision threshold to trade a few false alarms for fewer missed cancers.

**What I'd try next.** Lower the decision threshold and plot how recall on malignant trades against false alarms. Scale the features first. Replace the single split with cross validation so one lucky or unlucky split does not decide the result.
