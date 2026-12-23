# 3. Pneumonia from chest X-rays

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/03-pneumonia-xray/pneumonia_xray.ipynb)

![accuracy, recall and confusion matrix](results.png)

**The problem.** Look at a chest X-ray and say whether it shows pneumonia.

**The data.** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kermany et al., Cell 2018, CC BY 4.0, downloaded with `kagglehub`. The X-rays are of children aged one to five from Guangzhou Women and Children's Medical Center. The official `val` folder has only 16 images, so I cut my own validation set from `train`: 4,173 images to train on, 1,043 to validate, and the official 624 image test set kept aside.

**The model.** MobileNetV2 pretrained on ImageNet, frozen, with one new sigmoid output on top. Five epochs with Adam on a free Colab T4, which takes a few minutes.

**The score.**

| | |
|---|---|
| Validation accuracy (cut from `train`) | 96.9% |
| Test accuracy | 82.4% |
| Pneumonia caught (recall) | 388 of 390, 99.5% |
| Healthy X-rays cleared | 126 of 234, 53.8% |
| ROC AUC on test | 0.961 |

**What the numbers say.** The model almost never misses pneumonia. It only let 2 of 390 sick children through. But it calls almost half of the healthy X-rays pneumonia too, and that is where test accuracy falls from 97% to 82%.

Two things cause that. The training folder is about 3 to 1 pneumonia, so the model learns that "pneumonia" is the safe guess. And the test folder doesn't look like the training folder. Validation images cut from `train` score 97%, the official test images score 82%, which is a known quirk of this dataset and a good reminder that a validation split from the same folder can flatter a model. The AUC of 0.96 shows the model does rank sick X-rays above healthy ones. The 0.5 cut-off is just in the wrong place for this test set.

For a screening tool, catching nearly every case is the right side to err on. Sending half the healthy children for a second look is still too many false alarms to be useful.

**The X-rays it got wrong.** The 2 pneumonia cases it missed, then the 6 healthy X-rays it was most sure were pneumonia.

![X-rays the model got wrong](wrong_xrays.png)

The two misses are the less worrying half. The model gave them 0.48 and 0.36, so it was unsure and the first one only just fell under the cut-off. The false alarms are the real problem. The model called all six of those healthy chests pneumonia with 99% to 100% confidence, so on this test set its confidence can't be trusted on its own.

**What I'd try next.** Pick the threshold on a held out set instead of using 0.5, add class weights, unfreeze the top MobileNetV2 blocks for a short fine tune, and run Grad-CAM on the false alarms above to see what the model is looking at when it is so sure.
