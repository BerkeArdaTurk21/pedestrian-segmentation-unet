# Pedestrian Segmentation with U-Net (Penn-Fudan)

Binary semantic segmentation of street images: every pixel is classified as **pedestrian (1)** or **background (0)** with a U-Net built in TensorFlow / Keras.
Deep Learning Lab 10 (22.12.2026) — U-Net architecture and Keras implementation.

- **Live app:** https://berke-turk-pedestrian-segmentation-unet.streamlit.app/
- **Colab notebook (executed, with outputs):** https://colab.research.google.com/drive/1fI3KnxEgiSoNXLoZSCgnoDt_w8jx2KpC
- **Notebook in this repo:** [`notebooks/Lab10_UNet_PennFudan.ipynb`](notebooks/Lab10_UNet_PennFudan.ipynb)

## Results of the lab model (test set, 25 images, threshold 0.5)

| Subset | Images | Dice | IoU | Pixel accuracy | All-background accuracy |
|---|---|---|---|---|---|
| Train | 119 | 0.769 | 0.625 | 0.923 | 0.831 |
| Validation | 26 | 0.696 | 0.534 | 0.887 | 0.800 |
| **Test** | **25** | **0.693** | **0.530** | **0.902** | 0.838 |

- Mean per-image test Dice 0.705 ± 0.109 (range 0.403 – 0.848).
- Pixel accuracy is only 6.4 points above a model that predicts background everywhere, which is why Dice and IoU are the main metrics.
- Best epoch 23 of 25 (lowest validation loss), training time 96.8 s on a Colab T4 GPU, 7.76 M parameters.
- A threshold of 0.35 is best on validation (Dice 0.722) but slightly lowers the test Dice (0.689), so 0.5 is kept.

![Training and validation loss](results/loss_curve.png)

### Test predictions: image, ground truth, prediction

![Test predictions](results/test_predictions.png)

| Test image | Dice | Comment |
|---|---|---|
| PennPed00037 (best) | 0.848 | Body found almost completely; head, arm and feet edges missed. |
| FudanPed00020 (best) | 0.842 | Correct shape; the stretched-out arm is missed. |
| PennPed00029 (median) | 0.745 | Two of four people merge into one blob, background between them included. |
| FudanPed00015 (median) | 0.733 | False-positive blob near background cyclists; backpack partly missed. |
| FudanPed00036 (worst) | 0.516 | Thin, overlapping people: legs missed, one pair merged. |
| FudanPed00042 (worst) | 0.403 | Crowded scene with unlabelled people, which the model marks as pedestrians. |

![Error maps](results/error_maps.png)

Green = correct pedestrian pixels, red = false positives, blue = missed pixels. Errors concentrate on thin limbs, on people standing close together and on unlabelled people. Some small or partly hidden pedestrians are missed completely (e.g. FudanPed00037, FudanPed00065, PennPed00084; see `results/all_test_predictions.png`).

## Method

| Step | Setting |
|---|---|
| Dataset | [Penn-Fudan Pedestrian](https://www.cis.upenn.edu/~jshi/ped_html/), 170 images, 423 pedestrian instances, downloaded with Python |
| Masks | Instance masks (0 = background, 1…N = pedestrian IDs) merged into binary masks |
| Resizing | 128 × 128; images bilinear, masks nearest-neighbour; images scaled to [0, 1] |
| Split | Image level, seed 42: 119 train / 26 validation / 25 test ([`data/split.csv`](data/split.csv)) |
| Model | U-Net from the lab handout: encoder 32-64-128-256, bottleneck 512, transposed convolutions, concatenation skip connections, 1×1 sigmoid output |
| Training | Adam (lr 0.001), binary cross-entropy, batch size 8, 25 epochs, best weights by validation loss |
| Evaluation | Dice, IoU and pixel accuracy (dataset level and mean per image) |

## Limitations and improvement

1. **Small dataset** (119 training images, no augmentation): noisy validation loss and uncertain test scores.
2. **Low resolution and distorted aspect ratio**: thin limbs become a few pixels wide at 128 × 128, where most missed pixels occur.
3. **Incomplete labels and no instances**: unlabelled people count as false positives, touching people merge into one region.
4. **Class imbalance** (~83 % background) with plain binary cross-entropy favours background.

**Suggested improvement:** data augmentation (flips, random crops and scaling, small rotations, brightness / contrast), applied identically to image and mask. Further steps: 256 × 256 input with padding, BCE + Dice loss, early stopping.

## App model: images without people

Every Penn-Fudan image contains at least one pedestrian, so the lab model never saw an image without people and marks dark, upright shapes (for example rocks on a mountain photo) as pedestrians. The app therefore uses a second model: the same U-Net, trained on the same Penn-Fudan training images plus 740 person-free COCO images and 900 COCO images with people (data augmentation, BCE + Dice loss). If fewer than 560 of the 128 × 128 pixels are marked (limit chosen on validation images), the app reports "No pedestrian detected".

| Test images | Metric | Lab model | App model |
|---|---|---|---|
| Penn-Fudan (25) | Dice / IoU | 0.693 / 0.530 | **0.798 / 0.664** |
| COCO without people (200) | correctly empty | 3 | **169** |
| COCO with people (200) | person found | 200 | 135 |
| COCO with people (200) | Dice | 0.446 | **0.629** |

- The lab model "finds" a person in every COCO photo with people because it marks something in almost every image.
- Remaining errors: 31 of 200 person-free photos still get a false detection, and small or distant people can be missed.
- A first version with person-free images only missed a clearly visible man (FudanPed00020), because all images with people came from one dataset and all images without people from the other. Adding COCO images with people fixed this. That decision was made after seeing test results, so the Penn-Fudan and person-free scores are slightly optimistic.

![Images without people: lab model and app model](results/person_free_comparison.png)

Notebook: [`notebooks/Lab10_UNet_app_model.ipynb`](notebooks/Lab10_UNet_app_model.ipynb)

## Streamlit app

- **Segment an image:** choose one of eight sample test images (with ground truth, Dice and IoU) or upload a street photo; shows whether a pedestrian was detected, the probability map, the binary mask and the overlay; adjustable threshold; overlay download.
- **Results:** test metrics, loss curve, the three-column test figures with comments, error maps, Dice distribution, all 25 test predictions, per-image metrics and the comparison of the lab model with the app model.

Run locally:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Repository structure

```
notebooks/Lab10_UNet_PennFudan.ipynb   executed lab notebook (Colab, T4 GPU)
notebooks/Lab10_UNet_app_model.ipynb    training of the app model with COCO images
streamlit_app.py                        Streamlit app
requirements.txt                        app dependencies (tensorflow-cpu 2.22.0, same version as training)
models/unet_app.weights.h5              weights used by the app
models/unet_pennfudan.weights.h5        weights of the lab model
models/unet_pennfudan.keras             lab model, full saved model
results/                                figures, metrics.json, per-image metrics, training history
sample_images/                          8 test images and their binary masks
data/                                   split file and dataset notes
```

## References

- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 234–241. https://doi.org/10.1007/978-3-319-24574-4_28
- Wang, L., Shi, J., Song, G., & Shen, I. (2007). Object Detection Combining Recognition and Segmentation. ACCV. Penn-Fudan Pedestrian Database: https://www.cis.upenn.edu/~jshi/ped_html/
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common Objects in Context. ECCV. https://cocodataset.org
- TensorFlow / Keras documentation: https://www.tensorflow.org/guide/keras

The sample images in `sample_images/` are taken from the Penn-Fudan Pedestrian Database for demonstration only; the dataset itself is not included and is downloaded by the notebook.
