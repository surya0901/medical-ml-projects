# 4. Skin cancer classifier

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/04-skin-cancer/skin_cancer.ipynb)

![recall by type and confusion matrix](results.png)

**The problem.** Sort a dermatoscope photo of a skin lesion into one of 7 types, from an ordinary mole to melanoma.

**The data.** [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) from Tschandl, Rosendahl and Kittler, Scientific Data 2018, CC BY-NC 4.0, downloaded with `kagglehub`. 10,015 photos, and two out of three are moles (`nv`). Many lesions were photographed more than once, so I split by `lesion_id`. Every photo of one lesion lands on the same side, and the test set never contains a near copy of a training photo. That leaves 6,817 photos to train, 1,174 to validate and 2,024 to test.

**The model.** The project 3 MobileNetV2 with 7 softmax outputs and balanced class weights, so a missed dermatofibroma (18 in the test set) costs about 50 times what a missed mole does. Photos get random flips and small rotations. Stage 1 trains only the new head for 8 epochs. Stage 2 unfreezes the last 40 layers at a learning rate of 1e-5 for 10 more.

**The score.** Plain accuracy is the wrong number here, because always answering "mole" already gets 66.0%.

| | accuracy | balanced accuracy | melanoma caught |
|---|---|---|---|
| Always guess "mole" | 66.0% | 14.3% | 0 of 236 |
| Stage 1, frozen | 64.4% | 47.1% | 72 of 236 (31%) |
| Stage 2, fine tuned | 65.1% | **61.0%** | **113 of 236 (48%)** |

Balanced accuracy is the average recall over the 7 types, so every type counts equally however rare it is.

**What happened.** Fine tuning is what made this model useful. Basal cell carcinoma went from 10% caught to 56%, benign keratosis from 26% to 52%, and melanoma from 31% to 48%. The frozen model had leaned on actinic keratosis as a catch-all for anything unusual, calling 121 benign keratoses and 90 melanomas `akiec`. Fine tuning pulled those apart.

The price is moles. Recall on `nv` fell from 80% to 71%, and 140 moles are now flagged as melanoma, so only 39% of melanoma flags are right. That is the trade class weights ask for. For a skin check, a false alarm sends someone to a dermatologist, and a miss leaves a melanoma growing.

The honest bottom line: missing 52% of melanomas is not good enough for anything real. Published models on HAM10000 do much better with bigger networks and higher resolution.

**What I'd try next.** Validation accuracy peaked on the second fine tuning epoch at 75.3% and slid to 66.7% over the next eight, so I'd track balanced accuracy on the validation set every epoch and keep the best one. Train at a higher resolution than 224x224, try EfficientNet, and average predictions over a few flipped copies of each test photo.
