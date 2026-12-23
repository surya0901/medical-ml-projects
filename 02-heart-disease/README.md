# 2. Heart disease prediction

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/02-heart-disease/heart_disease.ipynb)

![feature importance and confusion matrix](results.png)

**The problem.** Given 13 routine details about a patient, such as age, cholesterol and chest pain type, say whether they have heart disease.

**The data.** The Cleveland [Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) data from the UCI Machine Learning Repository, CC BY 4.0, loaded with `ucimlrepo`. 303 patients, 6 of them missing `ca` or `thal`, which leaves 297. The target `num` runs from 0 to 4, and anything above 0 counts as disease. I held out 20%, which is 60 patients.

**The model.** A random forest with default settings. The four category columns (`cp`, `restecg`, `slope`, `thal`) are one-hot encoded so the model doesn't read the codes as amounts.

**The score.** 86.7% accuracy on the 60 test patients. It catches 20 of the 24 patients who have disease (83% recall) and wrongly flags 4 of the 36 who don't.

**What it learned.** The top three are all things a cardiologist actually measures during a workup:

- **Major vessels coloured (`ca`).** The number of major arteries that show up on fluoroscopy, which is the closest thing in this table to looking at the blockage directly.
- **Max heart rate (`thalach`).** How high the heart rate gets on a treadmill stress test.
- **ST depression (`oldpeak`).** How much the ECG dips under exercise.

Age and cholesterol come next. So the model mostly agrees with what doctors check, and it leans on the stress test and imaging results more than on the risk factors. One caution: `ca` and `thal` come from tests a patient only gets once a doctor is already worried, so this is closer to "read the test results" than "screen a healthy person".

**What I'd try next.** 60 patients is a small test set, so one or two patients move the accuracy by a few points. I'd switch to 5 fold cross validation, try a logistic regression to compare, and check the model on the Hungarian and Swiss patients in the same UCI dataset to see if it holds up at a different hospital.
