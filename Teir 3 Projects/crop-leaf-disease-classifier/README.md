# 🌿 Crop Leaf Disease Classifier

Train a neural network to recognize crop leaf diseases from photos, check how well it works, see **where on the leaf** it is looking, and measure **how much of the leaf is damaged**. It runs in Google Colab (use a free GPU), so nothing needs to be installed on your computer.

> ⚠️ Educational project, **not agronomic advice**. Confirm any diagnosis with an agricultural expert before treating a crop.

## Features
- Three data options: a demo subset of **PlantVillage** (downloaded automatically), a **ZIP** of your own photos, or a folder on **Google Drive** (one sub-folder per class)
- Data cleaning (skips unreadable files and tiny classes) and a **stratified** train / validation / test split
- **Transfer learning** with MobileNetV2: first train a new top layer, then fine-tune the last layers. Includes augmentation and class weights for unbalanced classes
- Honest evaluation on photos the model never saw: accuracy, macro-F1, per-class precision and recall, confusion matrix, most-confused pairs, example mistakes
- **Grad-CAM** heat map that shows where the model looked
- **Leaf damage measurement** with classic computer vision (no training needed): leaf segmentation, lesion detection, % of leaf damaged, number of spots
- Saves the model (`.keras`), class names, curves, reports and predictions for download

## What has and hasn't been tested

I built and checked this notebook in an environment **without TensorFlow and without internet**, so:

| Part | Status |
|---|---|
| Folder scanning, ZIP unpacking, cleaning, stratified split, class weights | ✅ Run and tested (with the synthetic demo dataset) |
| Plots: class counts, samples, curves, confusion matrix | ✅ Run and tested |
| Leaf damage measurement (segmentation, lesions, %) | ✅ Run and tested on synthetic leaves, see numbers below |
| PlantVillage download, tf.data pipeline, training, evaluation, saving, Grad-CAM | ⚠️ **Not run.** Written with standard Keras calls and reviewed carefully, but untested |

If a cell fails in Colab, copy the error message and the cell number to whoever helps you (or to Claude) so it can be fixed.

## Example: leaf damage measurement

The `examples/` folder has **synthetic leaves (drawn by code, not real photos)** with a known amount of painted damage, so the measurement can be checked against the truth. The left image is the input. The right image shows the detected leaf outline (blue) and the damaged area (red).

<img src="examples/damage_measurement.jpg" width="620">

How accurate is it? On 240 synthetic diseased leaves (spots, rust, blight, mildew; white, gray, dark and blue backgrounds), compared with the painted truth:

| | Result |
|---|---|
| Median error | 3.1 percentage points of leaf area |
| 90th percentile error | 5.4 points |
| Healthy leaves (60) measured above 5% damage | 1 of 60 (largest 5.0%) |
| Largest error | 20.5 points (below) |

When most of the leaf is damaged, the "healthy green" reference gets contaminated by damaged tissue and the damage is underestimated:

<img src="examples/damage_measurement_worst_case.jpg" width="620">

These numbers show that the method works on clean synthetic data. **They are not a promise for real photos.** Real leaves have shadows, veins, glare and natural color variation. Tune `LESION_DELTA` on your own photos.

## Example: smoke test of the whole pipeline

`examples/synthetic_leaf_dataset.zip` contains 200 small synthetic leaf images in 5 classes (healthy, leaf_spot, rust, blight, mildew). To check that the notebook works from end to end in a minute or two:

1. Set `DATA_SOURCE = "zip"` in the settings cell.
2. Run all cells and upload `synthetic_leaf_dataset.zip` when asked.
3. In the last step, upload one of the photos in `examples/sample_leaves/`.

The classes look very different from each other, so a high score here only proves the pipeline runs. It says nothing about real diseases. The script that made these images is `examples/make_synthetic_leaves.py`.

## Quick start
1. Download `Crop_Leaf_Disease_Classifier.ipynb` from this repository.
2. Open Google Colab, choose **File ▸ Upload notebook**, and select the file.
3. Choose **Runtime ▸ Change runtime type ▸ GPU (T4)**.
4. Run all cells (Runtime ▸ Run all). With the default settings it downloads about 830 MB of PlantVillage once, saves 300 tomato images per class, and trains.
5. Read the evaluation, upload a leaf photo at the end, and download the results ZIP.

## Your data

| `DATA_SOURCE` | What it does |
|---|---|
| `"plantvillage_demo"` | Public PlantVillage dataset (54,303 leaf photos, 38 classes) loaded through TensorFlow Datasets. Set `CROPS` (for example `["Tomato"]`) and `MAX_PER_CLASS` to keep it small |
| `"zip"` | Upload a ZIP with one folder per class |
| `"drive"` | Copy a folder from Google Drive (`DRIVE_DIR`) |

Folder layout for your own photos:

```
my_leaf_dataset/
├── healthy/            (JPG, PNG or BMP photos)
├── early_blight/
├── late_blight/
└── leaf_miner_damage/
```

**Use your own photos if you can.** PlantVillage photos were taken in a lab on plain backgrounds. Models trained only on them often do much worse on field photos. For your own dataset, aim for at least 100 photos per class with different lighting, backgrounds and leaves, and split the data **by plant**, not by photo, so near-copies of the same leaf can't appear in both training and test sets.

## How it works
1. **Data**: scan folders, skip unreadable files and classes with fewer than 10 photos, split 70 / 15 / 15 with every class in every split.
2. **Model**: MobileNetV2 pre-trained on ImageNet, with random flips, rotation, zoom and contrast during training, then global average pooling, dropout and one dense layer.
3. **Training**: phase 1 trains only the new top layer. Phase 2 unfreezes the last 40 layers (batch-norm layers stay frozen) with a much smaller learning rate. Early stopping keeps the best weights.
4. **Evaluation**: predictions on the untouched test set, with a classification report, confusion matrix and the most confused pairs.
5. **Grad-CAM**: the gradient of the predicted class score with respect to the last convolution maps shows which image regions pushed the model toward its answer.
6. **Damage measurement**: the leaf is separated from the plain background (border color as reference), healthy green is estimated from the greenest 30% of the leaf, and pixels whose color differs strongly count as damage. Thin veins and tiny specks are ignored.

## Settings
Edit the settings cell in the notebook:

| Setting | Default | Description |
|---|---|---|
| `DATA_SOURCE` | `"plantvillage_demo"` | `"plantvillage_demo"`, `"zip"` or `"drive"` |
| `CROPS`, `MAX_PER_CLASS` | `["Tomato"]`, `300` | PlantVillage subset |
| `IMG_SIZE`, `BATCH_SIZE` | `224`, `32` | Input size and batch size |
| `HEAD_EPOCHS`, `FINE_EPOCHS` | `5`, `5` | Epochs for the two training phases (set `FINE_EPOCHS = 0` to skip fine-tuning) |
| `FINE_TUNE_LAYERS` | `40` | How many layers of MobileNetV2 to fine-tune |
| `LR_HEAD`, `LR_FINE` | `1e-3`, `1e-5` | Learning rates |
| `VAL_FRAC`, `TEST_FRAC` | `0.15`, `0.15` | Validation and test shares |
| `LESION_DELTA` | `20` | Color difference that counts as damage (lower finds more) |

## Your results (fill in after you train)

| | |
|---|---|
| Dataset and classes | |
| Photos (train / val / test) | |
| Test accuracy | |
| Macro F1 | |
| Most confused classes | |

## Limitations
- A model trained on lab photos can be confidently wrong on field photos. Always look at the confidence and at the Grad-CAM map.
- PlantVillage contains several photos of the same leaf, so a random split leaks near-copies into the test set and accuracy looks higher than it will be on new leaves.
- The model only knows the diseases it was trained on. It will name one of them even for a healthy leaf or a different problem such as drought, nutrient deficiency or pests.
- The damage measurement needs **one leaf on a plain background**. Brown dead tissue on a very dark background, or white mildew on a white background, can be mistaken for background. Badly damaged leaves (about 70% or more) are underestimated.
- The damage bands (healthy-looking, mild, moderate, severe) are rough guides, not an agronomic standard.

## Project structure
```
crop-leaf-disease-classifier/
├── Crop_Leaf_Disease_Classifier.ipynb   # the notebook
├── examples/
│   ├── damage_measurement.jpg           # synthetic leaves and measurements
│   ├── damage_measurement_worst_case.jpg
│   ├── synthetic_leaf_dataset.zip       # 200 synthetic images for a smoke test
│   ├── sample_leaves/                   # photos to try in the last step
│   └── make_synthetic_leaves.py         # how the synthetic images were made
├── requirements.txt
├── LICENSE
└── README.md
```

## Run locally (optional)
```bash
pip install -r requirements.txt
jupyter notebook Crop_Leaf_Disease_Classifier.ipynb
```
The notebook uses `google.colab` for uploads and downloads, so local use needs small changes to those cells.

## Credits
PlantVillage: Hughes & Salathé (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, https://arxiv.org/abs/1511.08060

## License
MIT, see [LICENSE](LICENSE).
