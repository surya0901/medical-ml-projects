# Machine learning on real medical data

**Try it:** https://surya0901.github.io/medical-ml-projects/ shows you the eight X-rays my pneumonia model got most wrong and lets you read them first.

Five projects, from a table of tumour measurements to grading retina photos. Every model here was trained and tested on the real public dataset, and every number on this page comes from that run. Each project is one notebook that opens in Google Colab for free.

| | project | data | model | result |
|---|---|---|---|---|
| 1 | [Breast cancer](#1-breast-cancer) | 569 tumour samples, 30 measurements | random forest, logistic regression | **96.5%** accuracy, 40 of 43 cancers caught |
| 2 | [Heart disease](#2-heart-disease) | 297 patients, 13 details | random forest | **86.7%** accuracy, 20 of 24 with disease caught |
| 3 | [Pneumonia from X-rays](#3-pneumonia-from-chest-x-rays) | 5,856 chest X-rays | MobileNetV2, transfer learning | **99.5%** of pneumonia caught, AUC 0.96 |
| 4 | [Skin cancer](#4-skin-cancer) | 10,015 lesion photos, 7 types | MobileNetV2, fine tuned | **61%** balanced accuracy, 48% of melanoma caught |
| 5 | [Diabetic retinopathy](#5-diabetic-retinopathy) | 3,662 retina photos, grades 0 to 4 | MobileNetV2, frozen | **0.81** quadratic kappa |

> These are learning projects. None of these models is a medical tool, and none of them can diagnose anyone.

---

## 1. Breast cancer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/01-breast-cancer/breast_cancer.ipynb) · [full write-up](01-breast-cancer)

![breast cancer results](01-breast-cancer/results.png)

- **Data:** 569 tumour samples with 30 measurements of the cell nuclei. 114 held out for testing.
- **Random forest:** 96.5% accurate. It misses 3 of 43 malignant tumours.
- **Logistic regression:** 95.6% accurate. It misses 4 of 43.
- **Takeaway:** both look great on accuracy, but a missed cancer is the mistake that matters, and both still make it. A single patient separates the two, so neither is clearly better.

## 2. Heart disease

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/02-heart-disease/heart_disease.ipynb) · [full write-up](02-heart-disease)

![heart disease results](02-heart-disease/results.png)

- **Data:** 297 Cleveland patients with 13 details each. 60 held out for testing.
- **Random forest:** 86.7% accurate. It catches 20 of 24 patients with disease and wrongly flags 4 of 36 without.
- **Takeaway:** the top three details are the vessels seen on fluoroscopy, the max heart rate on a stress test and the ECG dip under exercise. Those are the tests a cardiologist actually runs, so the model leans on the same evidence a doctor would.

## 3. Pneumonia from chest X-rays

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/03-pneumonia-xray/pneumonia_xray.ipynb) · [full write-up](03-pneumonia-xray)

![pneumonia results](03-pneumonia-xray/results.png)

- **Data:** chest X-rays of children aged one to five. 4,173 to train, and the official test set of 624.
- **Frozen MobileNetV2:** catches 388 of 390 pneumonia cases, with an AUC of 0.96.
- **The catch:** it clears only 126 of 234 healthy X-rays. Accuracy is 97% on validation images cut from the training folder and 82% on the official test set.

These are the X-rays it got wrong. The first two are pneumonia it missed. The other six are healthy chests it called pneumonia.

![X-rays the model got wrong](03-pneumonia-xray/wrong_xrays.png)

- **Takeaway:** it was unsure about the two it missed (0.48 and 0.36). It was 99% to 100% sure about every healthy chest it flagged, so its confidence can't be trusted on its own.

## 4. Skin cancer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/04-skin-cancer/skin_cancer.ipynb) · [full write-up](04-skin-cancer)

![skin cancer results](04-skin-cancer/results.png)

- **Data:** 10,015 dermatoscope photos in 7 types from HAM10000. I split by lesion, so no near copy of a training photo lands in the test set of 2,024.
- **Why accuracy is the wrong number:** two thirds of the photos are moles, so always answering "mole" already scores 66%.

| | accuracy | balanced accuracy | melanoma caught |
|---|---|---|---|
| always guess "mole" | 66.0% | 14.3% | 0 of 236 |
| frozen MobileNetV2 | 64.4% | 47.1% | 72 of 236 |
| fine tuned | 65.1% | **61.0%** | **113 of 236** |

- **Takeaway:** fine tuning is what made this model useful. Basal cell carcinoma went from 10% caught to 56% and melanoma from 31% to 48%. It still misses half the melanomas, which is nowhere near good enough for real use.

## 5. Diabetic retinopathy

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/05-diabetic-retinopathy/diabetic_retinopathy.ipynb) · [full write-up](05-diabetic-retinopathy)

![diabetic retinopathy results](05-diabetic-retinopathy/results.png)

- **Data:** 3,662 retina photos from APTOS 2019, graded 0 (healthy) to 4 (proliferative). 733 held out for testing.
- **Score:** quadratic weighted kappa, which punishes a mistake by the square of how many grades off it is.
- **Frozen MobileNetV2:** kappa 0.81, with 91% of predictions within one grade of the truth.
- **Fine tuned:** kappa 0.75. Fine tuning made it worse here, so the frozen model is the one to keep.
- **Takeaway:** healthy eyes are handled well. Most grade 4 eyes get called grade 2, so the model sees the disease but underrates how bad it is.

---

## What I took away

- **Accuracy hides the mistake that matters.** In every project the useful number was a recall: missed cancers, missed pneumonia, missed melanoma.
- **Validation splits can flatter a model.** The pneumonia model scored 97% on validation images from its own training folder and 82% on the official test set.
- **Unbalanced data needs its own treatment.** My skin model is less accurate than always saying "mole", and it is still far better, because it catches 113 melanomas instead of none.
- **Fine tuning isn't always a win.** It lifted skin cancer balanced accuracy from 47% to 61%, and it dropped retinopathy kappa from 0.81 to 0.75.

## Run them yourself

Click any **Open in Colab** button above. Projects 1 and 2 run on the free CPU in seconds. Projects 3 to 5 train on images, so switch on the free GPU first (Runtime > Change runtime type > T4 GPU). Every dataset downloads inside the notebook, and none of them needs a Kaggle login.

Projects 3, 4 and 5 reuse the same MobileNetV2 and build on each other: two classes for pneumonia, seven unbalanced classes for skin lesions, and five ordered grades for the retina.

```
01-breast-cancer/          notebook, write-up, figure
02-heart-disease/
03-pneumonia-xray/
04-skin-cancer/
05-diabetic-retinopathy/
results/                   the numbers each notebook printed at the end of its run
tools/build_notebooks.py   source for all five notebooks
tools/figures.py           draws every figure on this page from results/
```

## Data and licenses

1. Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, [dataset 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). CC BY 4.0.
2. Heart Disease. Janosi, Steinbrunn, Pfisterer and Detrano. UCI Machine Learning Repository, [dataset 45](https://archive.ics.uci.edu/dataset/45/heart+disease). CC BY 4.0.
3. Chest X-Ray Images (Pneumonia). Kermany et al., Cell 2018. [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). CC BY 4.0.
4. HAM10000. Tschandl, Rosendahl and Kittler, Scientific Data 2018. [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000). CC BY-NC 4.0.
5. APTOS 2019 Blindness Detection, images from Aravind Eye Hospital, via [Hugging Face](https://huggingface.co/datasets/bumbledeep/aptos).

The project list and datasets follow the free "5 ML projects built on real medical data" guide by vikszzzzzz on Instagram. The code is MIT licensed, and the datasets keep their own licenses above.
