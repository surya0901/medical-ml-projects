# 5. Diabetic retinopathy grading

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/surya0901/medical-ml-projects/blob/main/05-diabetic-retinopathy/diabetic_retinopathy.ipynb)

![confusion matrices for both stages](results.png)

**The problem.** Grade a photo of the back of the eye from 0 (no diabetic retinopathy) to 4 (proliferative). This isn't yes or no. Calling a grade 4 eye a grade 3 is a small mistake, and calling it a 0 is a dangerous one.

**The data.** 3,662 retina photos from the APTOS 2019 Blindness Detection competition (images from Aravind Eye Hospital), loaded from [bumbledeep/aptos](https://huggingface.co/datasets/bumbledeep/aptos) on Hugging Face at 224x224. It comes as one set, so I split it 80/20: 2,929 to train and 733 to test. Half the training photos are grade 0 and only 166 are grade 3.

**The model.** The same frozen MobileNetV2 as projects 3 and 4, with 5 softmax outputs, random flips and small rotations. Stage 1 trains only the new head for 10 epochs. Stage 2 unfreezes the last 40 layers at a learning rate of 1e-5 for 8 more.

**The score.** Quadratic weighted kappa, the competition's own metric. It runs from 0 (chance) to 1 (perfect), and it punishes a mistake by the square of how many grades off it is.

| | accuracy | quadratic kappa | within one grade |
|---|---|---|---|
| Stage 1, frozen | 77.6% | **0.810** | 90.9% |
| Stage 2, fine tuned | 76.1% | 0.754 | 90.7% |

**What happened.** The frozen model is the better one, and fine tuning made it worse. It looks like a small accuracy dip, but the kappa shows a real cost. After fine tuning the model started calling 59 grade 2 eyes grade 1, up from 19, which is exactly the kind of one grade drift kappa is built to catch. Validation accuracy agrees: it peaked at 79.3% on the last frozen epoch and dropped as soon as fine tuning started, which points to overfitting on about 2,500 training photos.

Grade 0 is handled well either way: 356 of 364 healthy eyes are called healthy after fine tuning. The weak spot is grades 3 and 4. Most grade 4 eyes get called grade 2, which means the model sees disease but underrates how bad it is. On a screening tool that is the mistake that matters most.

**What I'd try next.** Stop fine tuning when validation kappa stops improving instead of after a fixed number of epochs. Treat the grade as a number and predict it with regression, which uses the order of the grades and is how most of the top APTOS entries did it. Train at a higher resolution, since the small lesions that separate grades 3 and 4 are hard to see at 224x224.
