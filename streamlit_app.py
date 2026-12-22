"""Streamlit app: pedestrian segmentation with a U-Net trained on Penn-Fudan and COCO images."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent
MODEL_WEIGHTS = ROOT / "models" / "unet_app.weights.h5"
RESULTS = ROOT / "results"
SAMPLES = ROOT / "sample_images"
IMG_SIZE = 128

st.set_page_config(page_title="Pedestrian Segmentation with U-Net", layout="wide")


def build_unet(input_shape=(128, 128, 3)):
    """Same U-Net as in the notebook and the lab handout (filters 32-512, sigmoid output)."""
    from tensorflow.keras import layers, Model

    def conv_block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same",
                          activation="relu",
                          kernel_initializer="he_normal")(x)
        x = layers.Conv2D(filters, 3, padding="same",
                          activation="relu",
                          kernel_initializer="he_normal")(x)
        return x

    inputs = layers.Input(shape=input_shape)
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D(pool_size=(2, 2))(c1)
    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D(pool_size=(2, 2))(c2)
    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D(pool_size=(2, 2))(c3)
    c4 = conv_block(p3, 256)
    p4 = layers.MaxPooling2D(pool_size=(2, 2))(c4)
    b = conv_block(p4, 512)
    u4 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(b)
    u4 = layers.Concatenate()([u4, c4])
    d4 = conv_block(u4, 256)
    u3 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(d4)
    u3 = layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 128)
    u2 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 64)
    u1 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 32)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(d1)
    return Model(inputs=inputs, outputs=outputs, name="U-Net")


@st.cache_resource(show_spinner="Loading the U-Net model...")
def load_model():
    model = build_unet((IMG_SIZE, IMG_SIZE, 3))
    model.load_weights(str(MODEL_WEIGHTS))
    return model


@st.cache_data
def load_metrics(file_name="metrics.json"):
    with open(RESULTS / file_name, encoding="utf-8") as f:
        return json.load(f)


def predict(model, image):
    """Returns the 128x128 pedestrian probability map for a PIL image."""
    small = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    x = np.asarray(small, dtype=np.float32)[np.newaxis] / 255.0
    return model.predict(x, verbose=0)[0, :, :, 0]


def to_original_size(prob, size):
    """Upsamples the probability map to the original image size (bilinear)."""
    img = Image.fromarray((prob * 255).astype(np.uint8))
    return np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def overlay(image, mask, color=(255, 40, 40), alpha=0.45):
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    tint = base.copy()
    tint[mask] = (1 - alpha) * base[mask] + alpha * np.array(color, dtype=np.float32)
    return Image.fromarray(tint.astype(np.uint8))


def heatmap(prob):
    import matplotlib

    rgba = matplotlib.colormaps["magma"](prob)
    return Image.fromarray((rgba[:, :, :3] * 255).astype(np.uint8))


def dice_iou(y_true, y_pred, eps=1e-7):
    intersection = np.sum(y_true & y_pred)
    total = np.sum(y_true) + np.sum(y_pred)
    union = np.sum(y_true | y_pred)
    return (2 * intersection + eps) / (total + eps), (intersection + eps) / (union + eps)


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


st.title("Pedestrian Segmentation with U-Net")
st.caption("Binary semantic segmentation (pedestrian = 1, background = 0) on the Penn-Fudan Pedestrian dataset · "
           "TensorFlow / Keras U-Net, 128 × 128 input")

tab_segment, tab_results, tab_about = st.tabs(["Segment an image", "Results", "About"])

with tab_segment:
    sample_files = sorted(SAMPLES.glob("*.jpg"))
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Image source", ["Sample test image", "Upload your own"], horizontal=True)
        image, gt_mask, name = None, None, None
        if source == "Sample test image":
            name = st.selectbox("Test image (never used for training)", [p.stem for p in sample_files])
            image = Image.open(SAMPLES / f"{name}.jpg").convert("RGB")
            mask_path = SAMPLES / "masks" / f"{name}_mask.png"
            if mask_path.exists():
                gt_mask = Image.open(mask_path)
        else:
            upload = st.file_uploader("Street image (JPG or PNG)", type=["jpg", "jpeg", "png"])
            if upload is not None:
                image = Image.open(upload).convert("RGB")
                name = Path(upload.name).stem
        threshold = st.slider("Probability threshold", 0.05, 0.95, 0.50, 0.05,
                              help="Pixels with a pedestrian probability at or above this value are marked as pedestrian. "
                                   "0.5 is the value used for the reported results.")
    with right:
        if image is None:
            st.info("Choose a sample test image or upload a street photo.")
        else:
            model = load_model()
            prob_small = predict(model, image)
            prob_full = to_original_size(prob_small, image.size)
            min_pixels = load_metrics("app_model_metrics.json")["min_pixels"]
            mask_small = prob_small >= threshold
            found = int(mask_small.sum()) >= min_pixels
            # A few leftover pixels are not a person: below min_pixels the mask is emptied.
            mask_small = mask_small & found
            mask_full = (prob_full >= threshold) & found
            mask_img = Image.fromarray((mask_full * 255).astype(np.uint8))
            overlay_img = overlay(image, mask_full)

            if found:
                st.success("Pedestrian detected")
            else:
                st.info(f"No pedestrian detected (fewer than {min_pixels} of the {IMG_SIZE}×{IMG_SIZE} pixels "
                        f"reach the threshold)")
            c1, c2 = st.columns(2)
            c1.image(image, caption=f"Original image ({image.size[0]}×{image.size[1]})", width="stretch")
            c2.image(overlay_img, caption="Prediction overlaid on the image", width="stretch")
            c3, c4 = st.columns(2)
            c3.image(heatmap(prob_full), caption="Pedestrian probability (dark = 0, bright = 1)", width="stretch")
            c4.image(mask_img, caption=f"Predicted binary mask (threshold {threshold:.2f})", width="stretch")

            st.write(f"Pedestrian pixels: **{mask_full.mean():.1%}** of the image")
            if gt_mask is not None:
                gt_small = np.asarray(gt_mask.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)) > 0
                dice, iou = dice_iou(gt_small, mask_small)
                g1, g2 = st.columns(2)
                g1.image(gt_mask, caption="Ground-truth mask", width="stretch")
                g2.metric("Dice (128×128)", f"{dice:.3f}")
                g2.metric("IoU (128×128)", f"{iou:.3f}")
            st.download_button("Download overlay (PNG)", png_bytes(overlay_img),
                               file_name=f"{name}_overlay.png", mime="image/png")

with tab_results:
    metrics = load_metrics()
    test = metrics["results"]["test"]
    st.info("These are the results of the lab model (notebook). The *Segment an image* tab uses a second model that was "
            "also trained on COCO images without and with people; the comparison is at the end of this page.")
    st.subheader("Test-set metrics (threshold 0.5)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dice", f"{test['dice']:.3f}")
    m2.metric("IoU", f"{test['iou']:.3f}")
    m3.metric("Pixel accuracy", f"{test['pixel_accuracy']:.3f}")
    m4.metric("All-background baseline accuracy", f"{test['all_background_accuracy']:.3f}")

    table = pd.DataFrame(metrics["results"]).T[
        ["images", "dice", "iou", "pixel_accuracy", "mean_image_dice", "mean_image_iou"]].astype(float)
    table["images"] = table["images"].astype(int)
    st.dataframe(table.round(4), width="stretch")
    st.caption(f"Dice and IoU pool all pixels of a subset; the mean_image columns average the per-image scores. "
               f"Best epoch {metrics['best_epoch']} of {metrics['epochs']} (lowest validation loss), "
               f"training time {metrics['train_seconds']:.0f} s. Best validation threshold "
               f"{metrics['best_val_threshold']} → test Dice {metrics['test_dice_at_best_val_threshold']:.3f}.")

    notes_path = RESULTS / "figure_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}

    def show_figure(file_name, title):
        path = RESULTS / file_name
        if path.exists():
            st.subheader(title)
            st.image(str(path), width="stretch")
            if file_name in notes:
                st.markdown(notes[file_name])

    show_figure("loss_curve.png", "Training and validation loss")

    st.subheader("Figure 1. Test images: (1) original, (2) ground truth, (3) U-Net prediction")
    st.markdown(notes.get("figure_1", ""))
    for path in sorted(RESULTS.glob("test_sample_*.png")):
        st.image(str(path), width="stretch")
        st.markdown(notes.get(path.name, ""))

    show_figure("error_maps.png", "Figure 2. Error maps (green TP, red FP, blue FN)")
    show_figure("dice_distribution.png", "Per-image Dice and validation threshold check")
    show_figure("sample_pairs.png", "Dataset: image, instance mask and binary mask")

    st.subheader("Limitations and suggested improvement")
    st.markdown(notes.get("limitations", ""))

    pf = load_metrics("app_model_metrics.json")
    st.subheader("Improved app model: trained with COCO images as well")
    st.markdown(notes["app_model"])
    labels = {"dice": "Penn-Fudan Dice", "iou": "Penn-Fudan IoU", "pixel_accuracy": "Penn-Fudan pixel accuracy",
              "images_with_people_found": "Penn-Fudan images with a pedestrian found (of 25)",
              "coco_people_dice": "COCO images with people: Dice",
              "coco_images_with_people_found": "COCO images with people: person found (of 200)",
              "person_free_correct": "Person-free COCO images: correctly empty (of 200)",
              "person_free_false_area": "Person-free COCO images: share of false pixels"}
    columns = {"baseline": "Lab model", "app model + rule": "App model"}
    comparison = pd.DataFrame({title: [pf["test"][key][k] for k in labels] for key, title in columns.items()},
                              index=list(labels.values()))
    st.table(comparison.map(lambda v: f"{v:.0f}" if v >= 1 else f"{v:.3f}"))
    show_figure("person_free_comparison.png", "Person-free test images: lab model vs app model")
    show_figure("pennfudan_comparison.png", "Penn-Fudan test images: lab model vs app model")

    all_path = RESULTS / "all_test_predictions.png"
    if all_path.exists():
        with st.expander("All test images (image, ground truth, prediction)"):
            st.image(str(all_path), width="stretch")
    per_image_path = RESULTS / "test_per_image_metrics.csv"
    if per_image_path.exists():
        with st.expander("Per-image test metrics"):
            st.dataframe(pd.read_csv(per_image_path).round(4), width="stretch")
    history_path = RESULTS / "training_history.csv"
    if history_path.exists():
        with st.expander("Training history (per epoch)"):
            st.dataframe(pd.read_csv(history_path).round(4), width="stretch")

with tab_about:
    metrics = load_metrics()
    st.markdown(f"""
**Dataset.** [Penn-Fudan Pedestrian](https://www.cis.upenn.edu/~jshi/ped_html/): 170 street images with instance masks
(0 = background, 1…N = one ID per pedestrian). All non-zero IDs were merged into one pedestrian class.

**Pre-processing.** Images resized to 128 × 128 with bilinear interpolation and scaled to [0, 1]; masks resized with
nearest-neighbour interpolation and binarised.

**Split.** Penn-Fudan, image level, seed 42: {metrics['split'].get('train')} train / {metrics['split'].get('val')} validation /
{metrics['split'].get('test')} test images. The sample images in this app come from the test set.

**Lab model.** U-Net from the lab handout: encoder 32-64-128-256 filters, bottleneck 512, decoder with transposed
convolutions and skip connections (concatenation), 1×1 convolution with sigmoid. {metrics['parameters']:,} parameters.
Adam (learning rate {metrics['learning_rate']}), binary cross-entropy, batch size {metrics['batch_size']},
{metrics['epochs']} epochs; weights of the epoch with the lowest validation loss are used.

**App model.** Every Penn-Fudan image contains a pedestrian, so the lab model never learned what an image without
people looks like. The app uses the same U-Net trained on the same Penn-Fudan training images plus
{load_metrics("app_model_metrics.json")["person_free_images"]["train"]} person-free COCO images and {load_metrics("app_model_metrics.json")["coco_people_images"]["train"]} COCO images with people, with data augmentation and BCE + Dice loss.
If fewer than {load_metrics("app_model_metrics.json")["min_pixels"]} of the 128 × 128 pixels reach the threshold, the app reports
"No pedestrian detected".

**In this app.** The image is resized to 128 × 128 for the model and the probability map is resized back to the original
size for the overlay. Dice and IoU for sample images are computed at 128 × 128, the same way as in the notebook;
they differ from the notebook's values because the app model is a different model.

Trained with TensorFlow {metrics['tensorflow']}.
""")
