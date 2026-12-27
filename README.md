# Transfer Learning, Fine-Tuning and Grad-CAM on STL-10

Ten-class image classification with an ImageNet-pretrained **ResNet-18** in PyTorch, comparing feature extraction with progressive fine-tuning, and using a hand-written Grad-CAM to see where the model looks.

```mermaid
flowchart LR
    A[STL-10<br/>8,000 balanced images<br/>70 / 15 / 15] --> B[Feature extraction<br/>frozen backbone]
    B --> C[Level 1<br/>layer4 + head]
    C --> D[Level 2<br/>whole network]
    C --> E[Pick by validation<br/>macro-F1]
    D --> E
    E --> F[Test metrics<br/>+ Grad-CAM]
```

## Results (1,200 test images)

| Measure | Feature extraction | Fine-tuned (Level 1) |
| --- | --- | --- |
| Accuracy | 0.9467 | **0.9592** |
| Macro precision | 0.9472 | **0.9595** |
| Macro recall | 0.9467 | **0.9592** |
| Macro F1 | 0.9465 | **0.9592** |
| Inference, batch 1 (ms/image) | 2.91 | 3.22 |
| Trainable parameters | 5,130 | 8,398,858 |

- Level 1 beat Level 2 on validation macro-F1 (0.9616 vs 0.9607).
- The largest gain was on **cat** (recall 0.833 to 0.908). **Deer** dropped (0.967 to 0.933).
- One seed and one split: the gain is likely, not conclusive.
- A separate baseline that trained all layers for 15 epochs reached 0.965 test accuracy (validation accuracy 0.958, against 0.962 for Level 1).

![Training curves](assets/training_curves.png)

<img src="assets/confusion_matrix.png" width="600" alt="Confusion matrix of the fine-tuned model">

## Grad-CAM

Columns: original, feature extraction, fine-tuned.

![Grad-CAM examples](assets/gradcam_highlights.png)

Over the whole test set the maps changed little: focus area 27.8% to 29.1%, central share 40.4% to 41.5%. [Full grid: 4 correct and 4 misclassified](assets/gradcam_grid.png).

## Data

[`tanganke/stl10`](https://huggingface.co/datasets/tanganke/stl10): 800 images per class, 96×96 resized to 224×224, ImageNet normalisation. Training augmentation: flip, rotation up to 10°, light colour jitter.

![Class distribution](assets/class_distribution.png)
![Sample images](assets/samples.png)

## Run

```bash
pip install -r requirements.txt
jupyter notebook CNN_Project.ipynb
```

A GPU is recommended. In Colab, upload `common.py` next to the notebook first.

> `common.py` is a reconstruction of the original data helper. The outputs saved in the notebook came from the original, so a re-run may give slightly different numbers.

## Structure

```
CNN_Project.ipynb   training, evaluation, Grad-CAM (with saved outputs)
common.py           data split and loaders
assets/             figures from the notebook run
results/            metrics as JSON
docs/analysis.md    fine-tuning strategy, discussion, limitations
```

## Team

Course project (Selected Topics in AI) by Shorouk Sayed Ahmed, Maya Mohammed and Omnia Ali.

**Omnia Ali:** progressive fine-tuning, before/after evaluation, analysis and the related paper sections.
