# AI-Generated Image Detector

A PyTorch classifier that tells real photographs apart from AI-generated images. It fine-tunes an ImageNet-pretrained **EfficientNet-B0** and explains each prediction with **Grad-CAM** heatmaps in a Streamlit app.

## Results

The test set uses only generators the model never saw during training (DALL-E 3, Midjourney v5 and Stable Diffusion XL), so the score reflects how well it handles new generators, not just familiar ones.

| Set | Images | Accuracy | Notes |
|---|---|---|---|
| Test (unseen generators) | 7,093 | **92.6%** | Macro F1 0.92; 94.2% of fakes caught |
| Validation | 5,294 | 88.2% | Generators: Stable Diffusion 1.3, Adobe Firefly |

Most remaining errors are real photos flagged as fake (352 of 4,093 real test images).

![Training curves](results/training_curves.png)
![Test confusion matrix](results/test_confusion_matrix.png)

## Dataset

About 70GB of images from several sources, so the model learns general signs of image generation rather than one generator's quirks.

**Real photos:** RAISE (high-resolution camera photos), Flickr, Imagenette and DPED. DPED adds smartphone photos (iPhone, Sony, BlackBerry); it was added after the model wrongly flagged real phone pictures as fake.

**AI-generated images:** DiffusionDB, Synthbuster (DALL-E 2 and 3, Midjourney v5, Stable Diffusion 1.3, 1.4, 2 and XL, Firefly, GLIDE), StyleGAN faces, and ImageNet-style sets from BigGAN, Stable Diffusion and Midjourney.

### How the splits avoid leakage

- **Fake images are split by generator.** Training, validation and test each use different generators (see `data_prep/integrate_datasets.py`), so no test fake comes from a generator seen in training.
- **Real images** are shuffled with a fixed seed and split 70/15/15.
- **DPED** photos are assigned to a split by scene, so the same scene never appears in two splits (`data_prep/process_dped.py`).
- AI images from an earlier version of the dataset go into training only.

The dataset itself is not in this repository. The scripts in `data_prep/` download or organise each source. `download_raise4k.py` needs the `RAISE_4k.csv` index from the RAISE dataset website.

## Training

- EfficientNet-B0 with the final layer replaced for two classes (REAL, FAKE)
- AdamW, learning rate 1e-5, weight decay 1e-4, batch size 32, 5 epochs
- Augmentation: random resized crop, horizontal flip, rotation, colour jitter, and random JPEG compression (quality 60 to 100) so the model can't rely on compression differences
- The checkpoint with the best validation ROC AUC is kept, then evaluated once on the test set

## Project structure

```text
app.py              Streamlit app: upload an image, get a prediction, confidence and Grad-CAM heatmap
detect.py           Command-line prediction for a single image
model.py            EfficientNet-B0 with a two-class head
dataset_loader.py   Dataset class, transforms and data loaders (expects train/val/test folders with ai/ and nature/)
train_model.py      Training loop, validation, test evaluation and plots
gradcam.py          Grad-CAM heatmap generation
deepfake_detector.pth   Trained weights
data_prep/          Scripts to download and organise the datasets
results/            Training curves and confusion matrices
```

## Usage

```bash
pip install -r requirements.txt

# Predict one image
python detect.py path/to/image.jpg

# Web app with Grad-CAM heatmaps
streamlit run app.py

# Retrain (dataset organised as dataset/train, dataset/val, dataset/test, each with ai/ and nature/)
python train_model.py
```

Run the `data_prep` scripts from the repository root, for example `python data_prep/integrate_datasets.py`.

## Next steps

- Reduce false positives on real photos, the main error type
- Multi-class attribution (which generator made an image)
- Frequency-domain features, which often expose generation artefacts
