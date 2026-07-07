# Thyroid Nodule Segmentation using U-Net

An end-to-end deep learning project that automatically detects and segments thyroid nodules in ultrasound images using a U-Net architecture. Trained on the TN3K dataset, the model achieves a **Dice score of 0.77** on the test set.

## Overview

Thyroid nodules are abnormal growths in the thyroid gland, some of which can be malignant. Radiologists typically identify them manually from ultrasound scans — a time-consuming process prone to inter-observer variability. This project automates nodule segmentation, marking the exact region of a nodule at the pixel level.

**Input:** Thyroid ultrasound image
**Output:** Binary segmentation mask highlighting the nodule region

## Dataset

- **TN3K** (Thyroid Nodule 3K) — 3,493 ultrasound images with pixel-wise ground-truth masks
- Train: 2,879 images | Test: 614 images
- Source: publicly available on Hugging Face (`haifan-gong/TN3K`)

## Approach

| Stage | Details |
|-------|---------|
| **Preprocessing** | Resize to 256×256, normalize to [0,1], binarize masks (0/1) |
| **Model** | U-Net (encoder–decoder with skip connections), ~31M parameters |
| **Loss** | Combined loss = Dice loss + Binary Cross-Entropy |
| **Optimizer** | Adam (learning rate 1e-4) |
| **Augmentation** | Horizontal flips |
| **Data loading** | Custom Keras data generator (batch-wise loading to stay memory-efficient) |
| **Callbacks** | ModelCheckpoint, ReduceLROnPlateau, EarlyStopping |

## Results

- **Dice Score: 0.77** on the test set
- Model reliably localizes nodule boundaries close to radiologist-annotated ground truth

## Key Learnings / Challenges

- **Large-file handling on the cloud:** Directly downloading the dataset to Google Drive repeatedly stalled due to Drive throttling large writes. Solved by downloading to local Colab storage first, then extracting.
- **Memory constraints:** Loading all 256×256 images into RAM caused crashes. Switched to a custom data generator that loads data in batches, enabling training at higher resolution without running out of memory.
- **Metric choice:** Accuracy is misleading for segmentation due to class imbalance (background dominates). Used the Dice coefficient, which directly measures overlap with the ground truth.
- **Loss function:** Moving from binary cross-entropy to a combined Dice + BCE loss improved the Dice score from 0.70 to 0.77.

## Tech Stack

Python, TensorFlow/Keras, OpenCV, NumPy, Matplotlib, Google Colab (GPU)

## How to Run

1. Download the TN3K dataset from Hugging Face
2. Run preprocessing to resize and normalize images
3. Train the U-Net model (or load the pre-trained weights)
4. Evaluate using the Dice score and visualize predictions

```python
# Load the trained model
import tensorflow as tf
model = tf.keras.models.load_model(
    "tn3k_unet_final.keras",
    custom_objects={"combined_loss": combined_loss,
                    "dice_loss": dice_loss,
                    "dice_coef": dice_coef}
)
```

## Future Work

- Push resolution / model depth further to target 0.80+ Dice
- Add benign vs. malignant classification
- Deploy as a web app (Gradio / Hugging Face Spaces) for live inference

---

*Built as a learning project in medical image segmentation.*
