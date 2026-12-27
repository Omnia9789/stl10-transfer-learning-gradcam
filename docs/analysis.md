# Fine-tuning and analysis

By Omnia Ali.

## Strategy
Fine-tuning started from the best feature-extraction weights of ResNet-18. Level 1 trained `layer4` and the head; Level 2 trained all layers, starting from the best Level 1 weights. AdamW (weight decay 1e-4), cosine schedule, batch size 32. Learning rate 1e-4 for pretrained layers and 1e-3 for the head. At most six epochs per level, with early stopping (patience 3) on validation macro-F1. BatchNorm layers in frozen blocks stayed in evaluation mode. The level was chosen on validation data only.

## Discussion
**Domain gap.** STL-10 was built from ImageNet, so the pretrained features already fit well. A likely source of the remaining gap is resolution (96×96 up-sampled to 224×224); this was not tested directly.

**Grad-CAM.** The maps changed little. Mean confidence on wrong predictions rose from 0.64 to 0.69.

**Cost.** Level 1 trained 8.4 million parameters instead of 5,130 and took 248 s for six epochs. The 517 s of the feature-extraction run is not comparable, because it used a different data loader and more epochs.

**Overfitting.** At the selected epoch, training accuracy was 0.990 and validation accuracy 0.962.

## Limitations
One seed and one split, with no paired significance test. Only ResNet-18 was fine-tuned. Images are low resolution. Timings come from a shared Colab GPU. The Grad-CAM statistics are proxies, and the qualitative remarks rest on eight images.

## Future work
Several seeds with a paired significance test, and higher-resolution images or a stronger backbone.
