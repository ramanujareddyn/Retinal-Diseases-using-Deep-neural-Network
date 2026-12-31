# EyeDeep-Net — Retinal Disease Classification

**An academic multiclass image-classification project using deep neural networks.**

EyeDeep-Net explores classifying retinal images with convolutional neural networks. The Python desktop application includes preprocessing, model training with different optimizers, evaluation visualizations, and an image-prediction workflow.

## Workflow

```mermaid
flowchart LR
    A[Labeled retinal images] --> B[Resize and normalize]
    B --> C[Data split and augmentation]
    C --> D[CNN training]
    D --> E[SGD / Adam comparisons]
    E --> F[Evaluation and confusion matrix]
    D --> G[Image prediction demo]
```

## Implementation

- OpenCV for image loading and resizing (32 × 32 pixels).
- Keras/TensorFlow convolutional models, including SGD and Adam variants.
- Image augmentation, normalization and categorical targets.
- Accuracy, macro precision, macro recall, F1-score and confusion matrices.
- A Tkinter interface for the training and prediction workflow.

## Repository files

| File | Purpose |
| --- | --- |
| `Main.py` | Desktop interface, preprocessing, training, evaluation and prediction |
| `test.py`, `test1.py` | Additional project scripts |
| `requirements.txt` | Historical dependency installation commands |
| Project DOCX files | Abstract, documentation and screenshots |

## Reproducing the project

This repository contains legacy research code. The original project expects a labeled `SelectedImages/` dataset directory and a writable `model/` directory. The dataset and trained weights are not present in the repository.

Use an isolated environment compatible with the historical TensorFlow 1.14 / Keras 2.3 dependencies. The current `requirements.txt` contains individual pip install commands rather than standard requirements-file syntax, so review it before installing. Modern Python and library versions may require migration.

After supplying appropriately licensed data and compatible dependencies, the desktop entry point is:

```bash
python Main.py
```

The app has not been execution-tested as part of this documentation update.

## Evaluation and limitations

For a reliable evaluation, split independent patients or original images before augmentation, retain an untouched test set, and document per-class results. The current code's augmentation and subsequent data splitting should be reviewed for potential data leakage before relying on any reported accuracy. Do not interpret predicted labels as clinical diagnoses.

**Status:** academic research prototype; not intended for clinical use or medical decision-making.
