# Diabetic Retinopathy Grading with CNNs (APTOS 2019)

**Samir Kerkar** · Undergraduate research, University of California, Irvine

Five-class severity grading of diabetic retinopathy from fundus photographs, on the public APTOS 2019 dataset. Every number below comes from the notebooks in this repo.

**Best result so far:** ImageNet-pretrained ResNet-50 at 384 px, **84.0% accuracy, 0.844 weighted F1, 0.916 quadratic weighted kappa** on 701 held-out test images.

📄 [Paper (PDF)](paper/DR_grading_APTOS.pdf) · [Paper (Markdown)](paper/DR_grading_APTOS.md)

> **Read this first.** These are single-seed results on one split. The second run's changes were chosen after looking at the first run's test errors, so its numbers lean optimistic and still need confirming on a fresh split or with cross-validation.

## The task

| Grade | Label | Images after dedupe |
|:-----:|-------|--------------------:|
| 0 | No DR | 1,796 |
| 1 | Mild NPDR | 338 |
| 2 | Moderate NPDR | 922 |
| 3 | Severe NPDR | 177 |
| 4 | Proliferative DR | 271 |

APTOS 2019 has 3,662 labeled images. 251 were exact copies of another image and 30 duplicate groups had conflicting grades, so I dropped those and kept **3,504**. Split is 70 / 10 / 20, stratified, made before any augmentation (2,452 train, 351 validation, 701 test).

## Results

### Run 1: 224 px, the study as designed

| Model | Parameters | Accuracy | Weighted F1 | Macro F1 | AUC (OvR) | QWK |
|-------|-----------:|---------:|------------:|---------:|----------:|----:|
| Baseline CNN (4 conv layers) | 0.26M | 74.5% | 0.702 | 0.415 | 0.874 | 0.712 |
| Custom CNN (8 conv layers, BN, GAP) | 4.83M | 58.6% | 0.539 | 0.344 | 0.828 | 0.492 |
| **ResNet-50 (pretrained)** | 23.60M | **79.5%** | **0.781** | **0.577** | **0.929** | **0.843** |

ResNet-50 was picked on validation. It got No DR right 97.5% of the time but found only 3 of 35 Severe and 19 of 54 Proliferative eyes. The custom CNN underfit.

### Run 2: 384 px, gentler fine-tuning, EfficientNet-B3, ordinal head

| Model | Input | Accuracy | Weighted F1 | Macro F1 | AUC (OvR) | QWK |
|-------|------:|---------:|------------:|---------:|----------:|----:|
| **ResNet-50** | 384 | **84.0%** | **0.844** | **0.718** | **0.956** | **0.916** |
| EfficientNet-B3, classifier | 384 | 83.2% | 0.834 | 0.696 | 0.944 | 0.907 |
| EfficientNet-B3, regression + tuned cut-points | 384 | 75.5% | 0.768 | 0.615 | n/a | 0.912 |
| Custom CNN, retrained with warmup | 224 | 75.0% | 0.757 | 0.614 | 0.931 | 0.870 |

![ResNet-50 recall by grade, run 1 vs run 2](figures/fig6_recall_run1_vs_run2.png)

| | |
|---|---|
| ![Run 2 confusion matrix](figures/fig7_confusion_matrix_run2.png) | ![Run 1 validation curves](figures/fig3_val_curves.png) |

What I take from it:

- **Resolution and a gentler schedule fixed most of the advanced-disease misses.** Severe recall went from 8.6% to 60.0%, Proliferative from 35.2% to 61.1%. It still misses about four in ten of those eyes.
- **The custom CNN's problem was the optimization.** A lower learning rate with warmup took it from 58.6% to 75.0%.
- **EfficientNet-B3 did not beat ResNet-50** here. The gap is inside single-seed noise.
- **The regression head is a trade.** Best Severe recall (77%), but Moderate recall dropped to 43%.
- 89 of the best model's 112 errors are one grade off.

## What's in the repo

| Path | What |
|------|------|
| `notebooks/DR_classification_APTOS.ipynb` | Run 1: dedupe, preprocessing, split, three models, metrics, Grad-CAM |
| `notebooks/DR_classification_APTOS_run2.ipynb` | Run 2: 384 px, EfficientNet-B3, regression head, retrained custom CNN |
| `results/` | Result tables, split counts and confusion matrices from both runs |
| `figures/` | Figures used in the paper |
| `paper/` | Write-up with methods, results and limitations |

## Reproduce

Both notebooks were run on a free Kaggle T4 GPU (36 minutes for run 1, 104 for run 2).

1. Join the [APTOS 2019 Blindness Detection](https://kaggle.com/competitions/aptos2019-blindness-detection) competition on Kaggle to get access to the data.
2. Create a Kaggle notebook, import one of the notebooks from `notebooks/`, and add the competition as input.
3. Turn on a GPU accelerator and internet (for the pretrained weights).
4. Run all. Results are written to `results*.csv` and `figures/` in the output.

The notebooks find the data folder under `/kaggle/input` on their own. To run elsewhere, point `DATA_DIR` at a folder holding `train.csv` and `train_images/`.

## Method in short

- **Preprocessing:** crop the black border, resize (224 or 384 px)
- **Imbalance:** class weights in the loss, no oversampling
- **Augmentation (train only):** flips, ±30° rotation, contrast and brightness jitter
- **Training:** Adam, gradient clipping, early stopping on validation loss with best weights restored
- **Selection:** best model picked on validation weighted F1, test set scored once per run
- **Metrics:** accuracy, weighted and macro F1, one-vs-rest AUC, quadratic weighted kappa

## Limitations

- One dataset from one hospital system, no external test set
- Single-grader labels, noisy between neighboring grades
- Exact duplicates are removed, but two photos of the same eye can still land on both sides of the split (APTOS has no patient IDs)
- One seed, and only 35 Severe test images, so per-grade numbers are uncertain
- Run 2 was tuned with run 1's test errors in view
- This is a classification benchmark, not a clinical evaluation

## Stack

Python · TensorFlow / Keras · scikit-learn · OpenCV · pandas · matplotlib

## Author

**Samir Kerkar**  
Undergraduate research, University of California, Irvine  
B.S. Mathematics, UC Irvine  
Samir2000VIP@gmail.com
