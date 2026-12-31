# PlantVillage leaf classification

Which labeled category best fits a leaf image? Five convolution and pooling blocks extract features, then a compact classifier maps them to the categories found in the training directory.

[Open the notebook](experiment.ipynb) · [Get the dataset on Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)

## Current evaluation · December 31, 2026

The original 15-class checkpoint is available and its inference path has been checked. A new held-out accuracy benchmark has not been completed: the verified labeled corpus and original split were unavailable in this evaluation workspace. **The 93.80% figure remains a historical notebook result from an unseeded split.**

A labeled 15-class PlantVillage test split with documented provenance, or an independent test source, is needed. Unlabeled examples and generated fixtures establish execution only. Full original training remains incomplete.

## Experiment record

The original notebook reported 93.80% test accuracy with 15 classes and an unseeded image split. The corrected training pipeline needs a fresh benchmark.

The original run tested the final epoch. Its three subsets shared a transform, so setting the evaluation transform disabled training augmentation. The revised notebook separates the views, stratifies the split and selects the best validation checkpoint. The historical curve provides context only.

![Training and validation accuracy by epoch](reports/accuracy.svg)

[Inspect the logged loss and accuracy values](reports/history.csv)

## How it works

| Stage | Design |
| --- | --- |
| Partition | Split each class into approximately 80% training, 10% validation and 10% testing. The split uses seed 42. Only the training view applies random augmentation. |
| Images | Resize to 256 × 256. Training images may be flipped horizontally or vertically, then rotated by up to 20 degrees. Evaluation uses the original orientation. |
| Network | Five 3 × 3 convolution and pooling blocks followed by a 64-unit dense layer with dropout |
| Optimization | AdamW at 0.001 and weight decay 0.01. Select the checkpoint with the highest validation accuracy. |
| Run | 25 epochs with a batch size of 32 and seed 42 |

## Run locally

Use Python 3.11 or 3.12 in a fresh virtual environment. From the repository root, install the dependencies and open the notebook.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab experiment.ipynb
```

Download the linked dataset under its source terms and extract it into `data/`. The default `DATA_DIR` is `data/PlantVillage`. Change it if the extracted folder is elsewhere. Supply at least two class folders with at least three images per class.

```text
data/PlantVillage/
    <leaf-category-1>/
    <leaf-category-2>/
    ...
```

Run the cells in order. On Kaggle, import the notebook and attach the linked dataset. The notebook checks both common Kaggle mount paths. For a short first run, set `EPOCHS = 1` and use a small copy of the dataset with every class represented. A GPU is recommended for the full run.

## Results from a new run

The notebook writes to `artifacts/plantvillage-leaf-classifier/`. Change `OUT` before each run to keep earlier artifacts.

| File | Contents |
| --- | --- |
| `best.pt` | Model state, label order and selected epoch |
| `history.json` | Training and validation losses and accuracy fractions by epoch |
| `metrics.json` | Selected epoch, validation accuracy and held-out test results |
| `confusion.csv` | Counts by actual class in rows and predicted class in columns |

## Limits and next experiment

Photos of the same leaf or similar backgrounds can cross an image-level split. A stronger evaluation would group related images and reserve field photographs. This experiment cannot diagnose crop health in the field.

The repository contains code and documentation. Dataset files and trained weights are not distributed in this repository.

## Offline test

After installing the notebook dependencies, run `python smoke_test.py` from the repository root. The test generates small images in a temporary directory, trains for one CPU epoch, restores the best checkpoint and checks the split boundaries, loss, class order and confusion matrix. It requires no downloads and measures pipeline behavior only.

## Local image demo

Train the notebook first, then run these commands from the project root.

~~~bash
python -m pip install -r requirements-app.txt
python app.py
~~~

The Gradio app uses the notebook checkpoint on CPU and binds only to localhost. It shows the three highest scores. These scores are uncalibrated. Only load weights you trust.

For the original deployment weights, use `python app.py --weights plant_disease_model.pth`. A current checkpoint stores the class names. The legacy file uses the original 15-class order, so keep that filename only for the original model. No model files are distributed with this project.

A check on 11 local JPEG examples used the original checkpoint. Each prediction produced 15 finite scores summing to one. The examples had no verified reference labels, so this check measures inference behavior only.
