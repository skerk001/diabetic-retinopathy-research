# Convolutional Neural Networks for Diabetic Retinopathy Grading from Fundus Images

Samir Kerkar · Undergraduate research, University of California, Irvine

## Abstract

Diabetic retinopathy (DR) is graded from fundus photographs on a five-step scale, and there are not enough trained graders to screen everyone who needs it. I trained three convolutional networks to grade DR severity on the public APTOS 2019 dataset (3,662 labeled images, 3,504 after removing duplicates): a small baseline CNN, a custom eight-layer CNN with batch normalization and global average pooling (4.8M parameters), and an ImageNet-pretrained ResNet-50 (23.6M parameters). Images were cropped to the retina, resized to 224 x 224, and split 70/10/20 with stratification before any augmentation. Class imbalance was handled with class weights in the loss. The model was chosen on validation weighted F1 and the test set was scored once.

**Results.** The pretrained ResNet-50 was selected on validation and reached 79.5% accuracy, 0.781 weighted F1, 0.577 macro F1, 0.843 quadratic weighted kappa and 0.929 one-vs-rest AUC on 701 test images. The baseline CNN reached 74.5% accuracy but a macro F1 of only 0.415. The custom CNN trained from scratch was the weakest model at 58.6% accuracy. Of ResNet-50's 144 test errors, 98 were one grade off. Recall was 97.5% for No DR but 8.6% for Severe and 35.2% for Proliferative, so as it stands the model cannot be relied on to find advanced disease.

**Follow-up run.** Raising the input to 384 px and fine-tuning with warmup lifted ResNet-50 to 84.0% accuracy, 0.844 weighted F1, 0.718 macro F1 and 0.916 kappa on the same test set. Severe recall rose from 8.6% to 60.0% and Proliferative from 35.2% to 61.1%. Retraining the custom CNN with a lower learning rate and warmup took it from 58.6% to 75.0% accuracy. These changes were chosen after looking at the first run's test errors, so the follow-up numbers are optimistic and need confirming on a fresh split.

I also report per-class performance, and confusion matrices for both runs. The main limits are a single data source, single-grader labels, low input resolution, and one random seed.

**Keywords:** diabetic retinopathy, convolutional neural network, fundus photography, class imbalance, transfer learning, Grad-CAM

## 1. Introduction

Diabetic retinopathy is damage to the small vessels of the retina caused by long-term diabetes. The International Diabetes Federation counted 463 million adults with diabetes in 2019 and projects 700 million by 2045 \[1\]. A pooled analysis of 35 population studies put the prevalence of any DR among people with diabetes at about 35% \[2\]. It is treatable when caught early, which is why guidelines call for regular retinal screening.

Screening means a trained grader looks at a fundus photograph and assigns one of five grades on the International Clinical Diabetic Retinopathy (ICDR) scale: no DR, mild, moderate or severe non-proliferative DR, or proliferative DR. The grade depends on which lesions are present (microaneurysms, hemorrhages, exudates, new vessels) and how widespread they are. The bottleneck is graders, not cameras. That makes it a natural image classification problem, and deep networks have reached specialist-level performance on the binary version of it (referable vs. not) \[5, 6\].

The five-class version is harder. Neighboring grades look alike, human graders disagree on them, and the severe grades are rare. This paper is a small, fully reproducible study of that five-class problem on public data. I wanted to answer three questions:

1.  How far does a small CNN trained from scratch get on a few thousand images?

2.  How much does an ImageNet-pretrained network add?

3.  Where do the errors go: between neighboring grades, or further?

The paper does not propose a new architecture. The custom model is a plain VGG-style network, and the contribution is a clean pipeline in which every reported number can be regenerated from the two notebooks.

## 2. Related work

**Handcrafted features.** Before deep learning, DR detection systems were built lesion by lesion. Niemeijer et al. \[3\] detected red lesions with pixel classification followed by a candidate classifier. Abràmoff et al. \[4\] evaluated the Iowa Detection Program, which combines several such detectors, for referable DR against a consensus of retinal specialists. These systems worked but each detector had to be engineered and tuned separately.

**Deep learning, binary task.** Gulshan et al. \[5\] trained an Inception-v3 network on 128,175 fundus images graded by ophthalmologists and reported an AUC of 0.991 for referable DR on EyePACS-1. Gargeya and Leng \[6\] reported an AUC of 0.97 for DR vs. no DR with a network trained on about 75,000 images. Both results are for a two-class decision and both used far more data than I have here.

**Five-class grading.** Results on the full ICDR scale are much lower. Pratt et al. \[7\] reported 75% accuracy with a CNN on the Kaggle EyePACS data. Qummar et al. \[8\] reported 80.8% with an ensemble of five pretrained networks on the same data. These two numbers are the most useful reference points for this paper, because they set what a realistic five-class accuracy looks like.

**Class imbalance.** In screening data most images are normal and the severe grades are a few percent each. The usual options are oversampling the minority classes, heavier augmentation on them, or weighting the loss. I use loss weighting because it leaves the dataset unchanged and is easy to report.

## 3. Data

All experiments use the training portion of the APTOS 2019 Blindness Detection dataset \[9\], the only part with public labels. It has 3,662 color fundus photographs from Aravind Eye Hospital in India, each graded 0 to 4 by a clinician. Image sizes and cameras vary.

**Table 1. APTOS 2019 labeled images by grade, as released.**

| Grade | Label            | Images | Share |
|-------|------------------|--------|-------|
| 0     | No DR            | 1,805  | 49.3% |
| 1     | Mild NPDR        | 370    | 10.1% |
| 2     | Moderate NPDR    | 999    | 27.3% |
| 3     | Severe NPDR      | 193    | 5.3%  |
| 4     | Proliferative DR | 295    | 8.1%  |
|       | Total            | 3,662  | 100%  |

Half the images are normal and the two most serious grades together are about 13%. A model that predicts "No DR" for everything is already 49% accurate, which is why accuracy alone is not a useful number here.

**Duplicates.** APTOS is known to contain repeated images, some with different grades. A repeated image that lands in both training and test inflates the test score. I hash every file and keep one copy of each. When exact copies carry different grades I drop all of them, because I can't tell which grade is right. This catches byte-identical files only, not two photographs of the same eye.

In this run, 251 images were exact copies of another image and 30 duplicate groups carried conflicting grades. Removing them left 3,504 of the 3,662 images.

**Split.** After deduplication the images are split 70% training, 10% validation, 20% test, stratified by grade, with a fixed seed. The split is made on original images. Augmentation is applied on the fly to training batches only, so the dataset size reported here is the number of real photographs.

**Table 2. Images per grade and split after deduplication.**

| Grade            | Train | Validation | Test | Total | Share |
|------------------|-------|------------|------|-------|-------|
| No DR            | 1,257 | 180        | 359  | 1,796 | 51.3% |
| Mild NPDR        | 236   | 34         | 68   | 338   | 9.6%  |
| Moderate NPDR    | 645   | 92         | 185  | 922   | 26.3% |
| Severe NPDR      | 124   | 18         | 35   | 177   | 5.1%  |
| Proliferative DR | 190   | 27         | 54   | 271   | 7.7%  |
| Total            | 2,452 | 351        | 701  | 3,504 | 100%  |

## 4. Methods

### 4.1 Preprocessing

Fundus photographs have a black border around the circular field of view, and its size differs between cameras. Each image is converted to grayscale, thresholded at a low intensity, and cropped to the bounding box of the non-black pixels. The crop is resized to 224 x 224 with area interpolation. Pixel values stay in 0 to 255 at this stage. Scaling is done inside each model, so the pretrained network can use its own ImageNet preprocessing and the other two simply divide by 255.

### 4.2 Augmentation and class weights

Training batches are augmented on the fly with random horizontal and vertical flips, rotation up to 30 degrees either way, and contrast and brightness changes of up to 20%. Validation and test images are never augmented.

For imbalance, each class gets a weight inversely proportional to its training count,

$$
w_c = \frac{N}{K \, n_c}
$$

where N is the number of training images, K = 5, and n_c is the count for class c. The loss is weighted cross-entropy,

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \log p_{i,\,y_i}
$$

with p the softmax output for the true grade. A missed Severe image therefore costs more than a missed No DR image, in proportion to how rare the class is.

### 4.3 Models

**Table 3. Models compared. Parameter counts are read from the built models.**

| Model            | Description                                                                                  | Parameters | Augmentation | Class weights |
|------------------|----------------------------------------------------------------------------------------------|------------|--------------|---------------|
| Baseline CNN     | 4 conv layers (32, 64, 128, 128 filters), no batch norm, GAP, Dense 128                      | 0.26M      | no           | no            |
| Custom CNN       | 4 blocks of two Conv-BN-ReLU layers (64, 128, 256, 512 filters), GAP, Dense 256, dropout 0.5 | 4.83M      | yes          | yes           |
| ResNet-50 \[14\] | ImageNet-pretrained backbone, GAP, dropout 0.5, 5-way softmax                                | 23.60M     | yes          | yes           |

The baseline is there to show what augmentation, class weighting and batch normalization buy. The custom CNN follows the VGG pattern \[15\]: all convolutions are 3 x 3 with same padding, two per block, and the filter count doubles each time the resolution halves. Two stacked 3 x 3 layers see the same 5 x 5 region as one 5 x 5 layer with fewer weights (18C² against 25C² for C channels) and one more non-linearity. Batch normalization \[10\] sits between each convolution and its ReLU. Global average pooling \[11\] replaces a flatten layer, which keeps the head at 0.13M parameters out of the model's 4.83M.

![Custom CNN architecture: input, four convolutional blocks, global average pooling, dense layer, softmax](../figures/fig1_architecture.png)

**Figure 1. Custom CNN.** Four blocks of two Conv-BN-ReLU layers with max pooling, then global average pooling and a 256-unit dense layer. Output shapes are shown under each stage. Parameter counts are from the built model.

### 4.4 Training

All models are trained in TensorFlow/Keras with Adam \[12\], batch size 32, gradient clipping at norm 1, and at most 50 epochs. Training stops when validation loss has not improved for 8 epochs, and the weights from the best epoch are restored.

The custom CNN uses cosine annealing with warm restarts \[13\]. Within a cycle of T = 10 epochs the learning rate at epoch position t is

$$
\eta_t = \eta_{\min} + \tfrac{1}{2}\,(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)
$$

with a peak of 1e-3 and a floor of 1e-6. The peak is the same in every cycle. L2 regularization (1e-4) is applied to the dense layer only.

![Learning rate over 50 epochs: cosine decay from 1e-3 to 1e-6 with a restart every 10 epochs](../figures/fig2_lr_schedule.png)

**Figure 2. Learning-rate schedule for the custom CNN.** Computed from the schedule object used in training. Early stopping can end the run before epoch 50.

The baseline uses a constant learning rate of 1e-3. ResNet-50 is trained in two stages at constant rates: 5 epochs at 1e-3 with the backbone frozen, then all layers at 1e-4. Its batch-norm layers are kept in inference mode throughout, which is the standard way to fine-tune on a small dataset.

## 5. Evaluation

The model to report is chosen by weighted F1 on the validation set. The test set is scored once, after that choice, and is not used for any tuning.

**Table 4. Metrics reported for every model.**

| Metric                          | What it measures                                                 | Why it is here                                          |
|---------------------------------|------------------------------------------------------------------|---------------------------------------------------------|
| Accuracy                        | share of images graded exactly right                             | easy to compare with prior work, but dominated by No DR |
| Weighted F1                     | per-class F1 averaged by class size                              | primary metric, used for model selection                |
| Macro F1                        | per-class F1 averaged equally                                    | shows whether the rare grades are being learned         |
| AUC, one-vs-rest                | how well each class is ranked against the rest                   | threshold-free. It does not measure calibration         |
| Quadratic weighted kappa \[17\] | agreement with the grader, penalizing errors by squared distance | standard for DR grading, since the grades are ordered   |

For class c with true positives TP, false positives FP and false negatives FN,

$$
\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad F1_c = \frac{2\,\text{Precision}_c\,\text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}
$$

Quadratic weighted kappa compares the observed confusion matrix O with the matrix E expected by chance from the row and column totals,

$$
\kappa = 1 - \frac{\sum_{i,j} w_{ij}\, O_{ij}}{\sum_{i,j} w_{ij}\, E_{ij}}, \qquad w_{ij} = \frac{(i-j)^2}{(K-1)^2}
$$

so calling a Proliferative eye normal costs sixteen times as much as calling it Severe.

I also report how many test errors are exactly one grade off. Adjacent-grade disagreement is common between human graders too, so that share says whether the model's mistakes are the understandable kind.

## 6. Results

All numbers are from one run with seed 42 on a Kaggle T4 GPU. Early stopping ended training after 40 epochs for the baseline, 26 for the custom CNN, and 5 frozen plus 11 fine-tuning epochs for ResNet-50.

### 6.1 Expectation before the run

I wrote this down before running anything. Prior five-class results on comparable data are 75% \[7\] and 80.8% \[8\] accuracy. I expected the pretrained ResNet-50 to beat the custom CNN, because a few thousand images is very little to learn retinal features from scratch. Had the custom CNN landed above 90%, I would have treated it as a leak or a bug until shown otherwise.

### 6.2 Overall performance

**Table 5. Test-set performance (n = 701).** ResNet-50 was the model selected on validation weighted F1.

| Model                      | Parameters | Validation weighted F1 | Accuracy  | Weighted F1 | Macro F1  | AUC (OvR) | QWK       |
|----------------------------|------------|------------------------|-----------|-------------|-----------|-----------|-----------|
| Baseline CNN               | 0.26M      | 0.704                  | 74.5%     | 0.702       | 0.415     | 0.874     | 0.712     |
| Custom CNN                 | 4.83M      | 0.517                  | 58.6%     | 0.539       | 0.344     | 0.828     | 0.492     |
| **ResNet-50 (pretrained)** | 23.60M     | **0.795**              | **79.5%** | **0.781**   | **0.577** | **0.929** | **0.843** |

![Validation loss and accuracy by epoch for the baseline CNN, custom CNN and ResNet-50](../figures/fig3_val_curves.png)

**Figure 3. Validation loss and accuracy by epoch for the three models.** Replotted from the training log. ResNet-50 epochs 1 to 5 are with the backbone frozen.

![Custom CNN training and validation loss and accuracy by epoch](../figures/fig4_custom_curves.png)

**Figure 4. Training and validation curves for the custom CNN.** Replotted from the training log.

**ResNet-50 is the best model on every metric,** which is what I expected. Fine-tuning peaked early. The lowest validation loss came at the third epoch after unfreezing, and training accuracy then kept climbing to 89% while validation accuracy stayed near 80%, so the model was starting to overfit when early stopping cut it off.

**The baseline looks better than it is.** It is only five points behind ResNet-50 on accuracy (74.5% against 79.5%) but far behind on macro F1 (0.415 against 0.577). Most of its accuracy comes from No DR and Moderate.

**The custom CNN did not train well.** It finished at 58.6% test accuracy, below the baseline, despite having batch normalization, augmentation and class weights. Validation accuracy fell to between 8% and 25% for epochs 2 to 8 and recovered only as the learning rate decayed (Figure 4). Training accuracy stayed below 59% throughout, so this is underfitting, not overfitting. My guess is the 1e-3 starting rate with batch normalization and no warmup, combined with class weights as high as 3.95, but I have not tested either. This result says the training setup needs work. It does not say the architecture can't do better.

### 6.3 Per-class performance of the selected model

**Table 6. ResNet-50 precision, recall and F1 by grade on the test set.**

| Grade            | Test images | Precision | Recall | F1    |
|------------------|-------------|-----------|--------|-------|
| No DR            | 359         | 0.962     | 0.975  | 0.968 |
| Mild NPDR        | 68          | 0.486     | 0.779  | 0.599 |
| Moderate NPDR    | 185         | 0.673     | 0.714  | 0.693 |
| Severe NPDR      | 35          | 0.375     | 0.086  | 0.140 |
| Proliferative DR | 54          | 0.792     | 0.352  | 0.487 |

![ResNet-50 confusion matrix on the 701 test images](../figures/fig5_confusion_matrix.png)

**Figure 5. ResNet-50 confusion matrix on the test set.** Counts and row percentages. Replotted from the run's counts.

**No DR is close to solved, the top of the scale is not.** 350 of 359 normal images were graded correctly. Mild and Moderate get mixed up with each other (40 Moderate called Mild, 11 Mild called Moderate). The real problem is advanced disease. Only 3 of 35 Severe images were graded Severe, and 26 were called Moderate. Of 54 Proliferative images, 19 were correct and 26 were called Moderate.

**Most errors are near misses, but not the ones that matter most.** 98 of the 144 errors (68%) are one grade off. The 26 Proliferative images called Moderate are two grades off, and those are the costly misses.

**The model ranks advanced cases better than it labels them.** Per-class AUC is 0.991 for No DR, 0.926 for Mild, 0.909 for Moderate, 0.882 for Severe and 0.934 for Proliferative. An AUC of 0.88 next to a recall of 9% for Severe means the Severe images do get relatively high Severe scores, but the highest-probability class is usually still Moderate. Tuning the decision thresholds or training with an ordinal loss are the obvious things to try.

### 6.4 Second run: 384 px, EfficientNet-B3, ordinal head

Run 1 left two clear problems: advanced disease was missed, and the custom CNN underfit. I ran a follow-up to see how much of that was fixable. Same images, dedupe, split and seed. What changed:

- input 384 x 384 instead of 224 x 224 for the pretrained models

- fine-tuning with 2 warmup epochs and one cosine decay from a peak of 1e-4, patience 6, head-only stage of 3 epochs

- predictions averaged over four flips of each image

- EfficientNet-B3 added, once as a classifier and once with a single regression output trained with squared error, with the four grade cut-points tuned for kappa on the validation set

- the custom CNN retrained at 224 px with a peak rate of 3e-4, 3 warmup epochs and no restarts

**This run is not a clean test.** I chose these changes after looking at run 1's test confusion matrix, and the test set is the same. The numbers below are therefore somewhat optimistic. Model selection still used validation only.

**Table 7. Run 2 test-set performance (n = 701), with run 1's best model for reference.** ResNet-50 at 384 px was selected on validation weighted F1.

| Model                                          | Input | Parameters | Validation weighted F1 | Accuracy  | Weighted F1 | Macro F1  | AUC (OvR) | QWK       |
|------------------------------------------------|-------|------------|------------------------|-----------|-------------|-----------|-----------|-----------|
| Run 1: ResNet-50                               | 224   | 23.60M     | 0.795                  | 79.5%     | 0.781       | 0.577     | 0.929     | 0.843     |
| **ResNet-50**                                  | 384   | 23.60M     | **0.843**              | **84.0%** | **0.844**   | **0.718** | **0.956** | **0.916** |
| EfficientNet-B3, classifier                    | 384   | 10.79M     | 0.827                  | 83.2%     | 0.834       | 0.696     | 0.944     | 0.907     |
| EfficientNet-B3, regression + tuned cut-points | 384   | 10.79M     | 0.801                  | 75.5%     | 0.768       | 0.615     | n/a       | 0.912     |
| Custom CNN, retrained                          | 224   | 4.83M      | 0.778                  | 75.0%     | 0.757       | 0.614     | 0.931     | 0.870     |

**Table 8. Recall by grade on the test set.**

| Grade            | Test images | Run 1: ResNet-50, 224 | ResNet-50, 384 | EfficientNet-B3, classifier | EfficientNet-B3, regression | Custom CNN, retrained |
|------------------|-------------|-----------------------|----------------|-----------------------------|-----------------------------|-----------------------|
| No DR            | 359         | 0.975                 | 0.975          | 0.975                       | 0.975                       | 0.955                 |
| Mild NPDR        | 68          | 0.779                 | 0.838          | 0.691                       | 0.676                       | 0.765                 |
| Moderate NPDR    | 185         | 0.714                 | 0.692          | 0.719                       | 0.432                       | 0.438                 |
| Severe NPDR      | 35          | 0.086                 | 0.600          | 0.429                       | 0.771                       | 0.486                 |
| Proliferative DR | 54          | 0.352                 | 0.611          | 0.704                       | 0.481                       | 0.611                 |

![ResNet-50 recall by grade on the test set, run 1 at 224 px against run 2 at 384 px](../figures/fig6_recall_run1_vs_run2.png)

**Figure 6. ResNet-50 recall by grade, run 1 against run 2.** Labels are correct / total test images.

![ResNet-50 at 384 px, confusion matrix on the 701 test images](../figures/fig7_confusion_matrix_run2.png)

**Figure 7. ResNet-50 at 384 px, confusion matrix on the test set.** Replotted from the run's counts.

**ResNet-50 gained 4.5 points of accuracy and most of it came from the advanced grades.** Severe went from 3 of 35 correct to 21 of 35, and Proliferative from 19 of 54 to 33 of 54. Macro F1 rose from 0.577 to 0.718 and kappa from 0.843 to 0.916. Errors fell from 144 to 112, and 89 of the 112 (79%) are one grade off. Per-class AUC is 0.995, 0.962, 0.948, 0.922 and 0.956 from No DR to Proliferative. I changed resolution, schedule and test-time averaging together, so I can't say how much each contributed. Fine-tuning ran 13 epochs before early stopping.

**It still misses about four in ten advanced eyes.** Nine Severe and nine Proliferative images were called Moderate, and ten Proliferative were called Severe. The last kind of error would still lead to a referral. The first two would not.

**EfficientNet-B3 did not beat ResNet-50.** 83.2% against 84.0% with less than half the parameters. With one seed that gap is inside the noise, so I read the two as equivalent here. EfficientNet-B3 was better on Proliferative (70%) and worse on Severe (43%).

**The regression head is a trade, not a win.** It has the highest Severe recall (77%) and a kappa of 0.912, level with the best model. But accuracy is 75.5% because Moderate recall collapsed to 43%. The tuned cut-points were 0.45, 1.40, 2.10 and 3.15, which leaves Moderate a band only 0.7 wide. Those cut-points were fit on 351 validation images with 18 Severe among them, so they are not stable. With the default cut-points the same model scored 77.9% accuracy and 0.902 kappa.

**The custom CNN's problem in run 1 was the optimization.** With a lower rate and warmup it reached 75.0% accuracy and 0.870 kappa, up from 58.6% and 0.492. It now edges the run 1 baseline on accuracy (74.5%) and is well ahead on macro F1 (0.614 against 0.415). It is still about nine points behind the pretrained models at 384 px, though it was also trained at lower resolution.

## 7. Interpretability

A classifier that scores well could still be keying on something irrelevant, such as the camera, the crop, or image brightness. Grad-CAM \[16\] gives a rough check. For a predicted class c it takes the gradient of the class logit with respect to each feature map A^k of the last convolutional block, averages it over the spatial positions to get one weight per map, and forms a weighted sum:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i}\sum_{j} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L^c = \mathrm{ReLU}\!\left( \sum_k \alpha_k^c A^k \right)
$$

Here y^c is the logit before the softmax and Z is the number of spatial positions (14 x 14 for the custom CNN). The map is upsampled to 224 x 224 and overlaid on the image.

In run 1 I applied it to the custom CNN on the first two test images of each grade, in the order the split produced them, so the examples were not picked for looking good and included wrong predictions.

What this can and cannot show: a 14 x 14 map says which region of the retina drove the prediction. It cannot confirm that the model found a specific microaneurysm or exudate. That would need lesion-level annotations, which APTOS does not have.

The maps from run 1 were not informative. The custom CNN was the weakest model at 58.6% accuracy, its maps covered most of the retina, and it graded several of the more advanced example images as Mild. Where a model looks matters little when its answer is wrong, so I make no interpretability claim and do not reproduce the panel here. It is in the run 1 notebook output. Grad-CAM on the 384 px ResNet-50 is the version worth doing next.

## 8. Limitations

- **One dataset, one source.** All images come from one hospital system. There is no external test set, so nothing here says how the models do on other cameras or populations.

- **Label noise.** Each image has a single grade from one clinician. Some of the model's adjacent-grade errors will be disagreements with a label that another grader would also dispute.

- **Near-duplicates.** The hash check removes identical files only. Two photographs of the same eye, or of both eyes of one patient, can still fall on either side of the split. APTOS has no patient IDs, so I can't split by patient.

- **Resolution.** At 224 x 224 a microaneurysm is a pixel or two. Run 2 at 384 px helped. Resolutions above that are untested.

- **One seed.** Results from a single split and seed on a few hundred test images have wide uncertainty, especially for Severe (35 test images). The numbers should be read with that in mind until the run is repeated over several seeds.

- **No DME.** Diabetic macular edema is graded separately and is not covered.

- **Not a clinical evaluation.** This is a classification benchmark. It does not test the model as a screening tool.

**Run 2 was designed with the test set in view.** Its changes respond to run 1's test errors and it is scored on the same 701 images. The gain is large enough that I don't think it is all selection, but the honest way to report run 2 is as a promising follow-up until it holds on a new split or under cross-validation.

## 9. Conclusion

On 3,504 deduplicated APTOS images, a pretrained ResNet-50 reached 79.5% test accuracy and a quadratic weighted kappa of 0.843, in line with published five-class results of 75% \[7\] and 80.8% \[8\]. Back to the three questions:

1.  **A small CNN from scratch.** The four-layer baseline got 74.5% accuracy but a macro F1 of 0.415, so it mostly learned the common grades. The deeper custom CNN did worse (58.6%) because it underfit under this training setup.

2.  **What pretraining adds.** Five points of accuracy over the baseline, and much more where it counts: macro F1 from 0.415 to 0.577 and kappa from 0.712 to 0.843.

3.  **Where the errors go.** 68% of ResNet-50's errors are one grade off. The exception is advanced disease: recall is 8.6% for Severe and 35.2% for Proliferative, and most of those images are pulled down to Moderate.

The result I'd stress from the first run is the last one. A model with 79.5% accuracy and 0.93 AUC still missed most Severe and Proliferative eyes, which is exactly what a screening tool must not do.

The follow-up run shows a large part of that was fixable. At 384 px with a gentler fine-tuning schedule, the same ResNet-50 reached 84.0% accuracy and 0.916 kappa, with recall of 60% for Severe and 61% for Proliferative. Fixing the custom CNN's schedule took it from 58.6% to 75.0%. Two cautions apply: the follow-up was tuned after seeing the first run's test errors, and even at its best the model misses about four in ten advanced eyes.

Next steps, in order: confirm run 2 on a fresh split or with 5-fold cross-validation over several seeds, separate the effect of resolution from the schedule and flip averaging, run Grad-CAM on the ResNet-50, and then try higher resolution and a small ensemble.

## Code and data availability

The notebook that produces every table and figure is DR_classification_APTOS.ipynb. The data are available from the APTOS 2019 competition page on Kaggle \[9\].

The follow-up run in section 6.4 is DR_classification_APTOS_run2.ipynb.

Both notebooks, the result tables and the figures are at [github.com/skerk001/diabetic-retinopathy-research](https://github.com/skerk001/diabetic-retinopathy-research).

## References

1.  International Diabetes Federation. *IDF Diabetes Atlas*, 9th edition. Brussels, 2019.

2.  Yau JWY, Rogers SL, Kawasaki R, et al. Global prevalence and major risk factors of diabetic retinopathy. *Diabetes Care*. 2012;35(3):556-564.

3.  Niemeijer M, van Ginneken B, Staal J, Suttorp-Schulten MSA, Abràmoff MD. [Automatic detection of red lesions in digital color fundus photographs](https://pubmed.ncbi.nlm.nih.gov/15889546/). *IEEE Transactions on Medical Imaging*. 2005;24(5):584-592.

4.  Abràmoff MD, Folk JC, Han DP, et al. [Automated analysis of retinal images for detection of referable diabetic retinopathy](https://iro.uiowa.edu/esploro/outputs/journalArticle/Automated-analysis-of-retinal-images-for/9983805904702771). *JAMA Ophthalmology*. 2013;131(3):351-357.

5.  Gulshan V, Peng L, Coram M, et al. [Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs](https://www.pubmed.gov/27898976/). *JAMA*. 2016;316(22):2402-2410.

6.  Gargeya R, Leng T. [Automated identification of diabetic retinopathy using deep learning](https://pubmed.ncbi.nlm.nih.gov/28359545/). *Ophthalmology*. 2017;124(7):962-969.

7.  Pratt H, Coenen F, Broadbent DM, Harding SP, Zheng Y. Convolutional neural networks for diabetic retinopathy. *Procedia Computer Science*. 2016;90:200-205.

8.  Qummar S, Khan FG, Shah S, et al. A deep learning ensemble approach for diabetic retinopathy detection. *IEEE Access*. 2019;7:150530-150539.

9.  Asia Pacific Tele-Ophthalmology Society. [APTOS 2019 Blindness Detection](https://kaggle.com/competitions/aptos2019-blindness-detection). Kaggle, 2019.

10. Ioffe S, Szegedy C. Batch normalization: accelerating deep network training by reducing internal covariate shift. *ICML*. 2015:448-456.

11. Lin M, Chen Q, Yan S. Network in network. *ICLR*. 2014.

12. Kingma DP, Ba J. Adam: a method for stochastic optimization. *ICLR*. 2015.

13. Loshchilov I, Hutter F. SGDR: stochastic gradient descent with warm restarts. *ICLR*. 2017.

14. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR*. 2016:770-778.

15. Simonyan K, Zisserman A. Very deep convolutional networks for large-scale image recognition. *ICLR*. 2015.

16. Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV*. 2017:618-626.

17. Cohen J. Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*. 1968;70(4):213-220.
