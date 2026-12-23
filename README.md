# Machine learning on real medical data

Five projects that go from a table of tumour measurements to grading retina photos. Each one is a single notebook that runs for free in Google Colab, with a short write-up of what the model got right, what it got wrong and why.

| | project | data | model | headline result |
|---|---|---|---|---|
| 1 | [Breast cancer](01-breast-cancer) | 569 tumour samples, 30 measurements | logistic regression, random forest | 96.5% accuracy, 40 of 43 malignant caught |
| 2 | [Heart disease](02-heart-disease) | 297 patients, 13 details | random forest | 86.7% accuracy, 20 of 24 with disease caught |
| 3 | [Pneumonia from X-rays](03-pneumonia-xray) | 5,856 chest X-rays | MobileNetV2, transfer learning | 99.5% of pneumonia caught, AUC 0.96 |
| 4 | [Skin cancer](04-skin-cancer) | 10,015 lesion photos, 7 types | MobileNetV2 + class weights | 61% balanced accuracy, 48% of melanoma caught |
| 5 | [Diabetic retinopathy](05-diabetic-retinopathy) | 3,662 retina photos, grades 0 to 4 | MobileNetV2, 5 grades | quadratic kappa 0.81 |

## Running them

Click the **Open in Colab** button at the top of any project's README. Projects 1 and 2 run on the free CPU in seconds. Projects 3 to 5 train on images, so switch on the free GPU first (Runtime > Change runtime type > T4 GPU). Every dataset downloads from inside the notebook, and none of them needs a Kaggle login.

Projects 1 and 2 are classic machine learning on tables. Projects 3, 4 and 5 reuse the same frozen MobileNetV2, so they build on each other: two classes for pneumonia, seven unbalanced classes for skin lesions, and five ordered grades for the retina.

## What I took away

- **Accuracy hides the mistake that matters.** In every project the useful number was a recall: missed cancers, missed pneumonia, missed melanoma. The breast cancer model is 96% accurate and still misses 3 of 43 malignant tumours.
- **Validation splits can flatter a model.** The pneumonia model scored 97% on validation images cut from its own training folder and 82% on the official test set.
- **Unbalanced data needs its own treatment.** Two thirds of the skin photos are ordinary moles, so a model that always says "mole" scores 66%. My skin model scores 65%, and it is still far better than guessing, because it catches 48% of melanomas instead of none.
- **Fine tuning isn't always a win.** Unfreezing the top of MobileNetV2 lifted skin cancer balanced accuracy from 47% to 61%. On the retina photos the same step dropped kappa from 0.81 to 0.75, so the frozen model is the better one there.

## Repo layout

```
01-breast-cancer/          notebook, README, figure
02-heart-disease/
03-pneumonia-xray/
04-skin-cancer/
05-diabetic-retinopathy/
results/                   the numbers each notebook printed at the end of its run
tools/build_notebooks.py   source for all five notebooks
tools/figures.py           draws the README figures from results/
```

## Data and licenses

1. Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, [dataset 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). CC BY 4.0.
2. Heart Disease. Janosi, Steinbrunn, Pfisterer and Detrano. UCI Machine Learning Repository, [dataset 45](https://archive.ics.uci.edu/dataset/45/heart+disease). CC BY 4.0.
3. Chest X-Ray Images (Pneumonia). Kermany et al., Cell 2018. [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). CC BY 4.0.
4. HAM10000. Tschandl, Rosendahl and Kittler, Scientific Data 2018. [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000). CC BY-NC 4.0.
5. APTOS 2019 Blindness Detection, images from Aravind Eye Hospital, via [Hugging Face](https://huggingface.co/datasets/bumbledeep/aptos).

The project list and datasets follow the free "5 ML projects built on real medical data" guide by vikszzzzzz on Instagram.

**These are learning projects. None of these models is a medical tool, and none of them can diagnose anyone.**

The code is MIT licensed. The datasets keep their own licenses above.
