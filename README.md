# Steel Surface Defect Classification with Vision Transformer (ViT)

**Course:** Digital Image Processing and Pattern Recognition  
**Application:** Industrial / Automated Quality Inspection  
**Framework:** PyTorch | **Environment:** Google Colab

## Project Overview

This project investigates Vision Transformers (ViTs) for automatic classification of steel surface defects using the NEU-CLS dataset. A compact ViT is implemented in PyTorch and compared with a small Convolutional Neural Network (CNN) baseline using the same data split and training protocol.

The implementation is an adaptation of the approach described by Vasan et al. (Heliyon, 2024), not an exact reproduction. It uses grayscale images resized to 64 × 64 pixels and a stratified training, validation and test split.

## Dataset

The [NEU Surface Defect Database](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm) (NEU-CLS) contains 1,800 grayscale images with an original resolution of 200 × 200 pixels. The six balanced defect classes each contain 300 images.

| Class | Images |
|---|---:|
| Crazing | 300 |
| Inclusion | 300 |
| Patches | 300 |
| Pitted Surface | 300 |
| Rolled-in Scale | 300 |
| Scratches | 300 |

The stratified split uses random seed 42:

| Split | Percentage | Images |
|---|---:|---:|
| Training | 70% | 1,260 |
| Validation | 15% | 270 |
| Testing | 15% | 270 |

The notebook checks image integrity, dimensions, channels and exact duplicates. The saved run reported no corrupted images and one exact-duplicate group within a class. Duplicate removal or group-aware splitting is not implemented.

## Methodology

1. **Data acquisition:** Download and inspect the NEU-CLS dataset.
2. **Preprocessing:** Resize grayscale images to 64 × 64 pixels and normalize using training-set statistics.
3. **Data augmentation:** Apply horizontal and vertical flips, small rotations and translations, and brightness/contrast jitter to training images only.
4. **Patch embedding:** Divide each image into 64 non-overlapping 8 × 8 patches and project them into a 64-dimensional embedding space.
5. **Transformer encoder:** Add a learnable classification token and positional embeddings; process the sequence using multi-head self-attention and feed-forward layers.
6. **Classification:** Predict one of the six defect classes from the classification token.
7. **Training and evaluation:** Train the ViT and CNN baseline, retain the weights with the best validation accuracy, and evaluate on the held-out test set.

## Model and Training Configuration

| Setting | Value |
|---|---|
| Input | 1 × 64 × 64 |
| Patch size | 8 × 8 |
| Number of patches | 64 |
| Embedding dimension | 64 |
| Transformer encoder blocks | 6 |
| Attention heads | 4 |
| MLP hidden dimension | 128 |
| ViT dropout | 0.1 |
| Epochs | 100 |
| Batch size | 64 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.05 |
| Loss | Cross-entropy |
| Learning-rate schedule | Cosine decay with 5 warm-up epochs |
| Random seed | 42 |
| Recorded GPU | NVIDIA Tesla T4 |

The CNN baseline consists of four convolutional blocks followed by global average pooling and a classification head. Both models are trained from scratch.

## Experimental Results

The following results are from the saved Colab experiment on the 270-image test set. Precision, recall and F1-score are macro-averaged across the six classes.

| Metric | ViT | CNN |
|---|---:|---:|
| Test accuracy | 94.81% | **98.89%** |
| Macro precision | 95.07% | **98.89%** |
| Macro recall | 94.81% | **98.89%** |
| Macro F1-score | 94.79% | **98.88%** |
| Best validation accuracy | 98.52% | 100.00% |
| Best epoch | 72 | 54 |
| Parameters | 209,734 | 98,406 |
| Training time (s) | 150.71 | 132.23 |
| Inference time (ms/image) | 0.1639 | 0.0606 |
| Test errors | 14 | 3 |

Inference time is the average per-image time measured over repeated batched test-set passes after warm-up; it is not single-image end-to-end latency.

The CNN achieved higher accuracy and macro F1-score while using fewer parameters and less computation time in this experiment. The most frequent ViT error was classifying Inclusion as Pitted Surface. Patches and Rolled-in Scale were classified correctly in all ViT test examples.

## Repository Structure

Suggested layout for the notebook and the extracted results archive (original filenames retained):

```text
Steel-Defect-ViT/
├── README.md
├── NEU CLS ViT Colab.ipynb
└── Steel_Defect_ViT_Final_Results/
    ├── results summary.csv
    ├── results.json
    ├── per class vit.csv
    ├── per class cnn.csv
    ├── vit best.pt
    ├── cnn_best.pt
    ├── cm ViT.png
    ├── cm CNN.png
    ├── curves ViT.png
    ├── curves CNN.png
    ├── examples correct.png
    ├── examples wrong.png
    ├── patches.png
    ├── samples.png
    └── pipeline diagram.png
```

The `.ipynb` notebook contains all Python implementation code. The `.pt` files contain the saved model weights. CSV and JSON files contain evaluation metrics, and PNG files show the results and project illustrations.

## How to Run

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `NEU CLS ViT Colab.ipynb` or open the notebook from this GitHub repository through Colab's GitHub tab.
3. Select **Runtime → Change runtime type → GPU** (a T4 GPU is sufficient).
4. Select **Runtime → Run all**. The notebook attempts to download and extract `NEU-CLS.rar` automatically using `gdown`.
5. If the automatic download fails, download the archive from the official dataset page and upload it when prompted, or place it at `/content/NEU-CLS.rar`.
6. After execution, retrieve the generated files from `Steel_Defect_ViT_Final_Results`.

The notebook uses Python, PyTorch, torchvision, NumPy, pandas, Matplotlib, Pillow, scikit-learn and gdown. Most are provided by Colab; if needed, install missing packages using:

```python
%pip install torch torchvision numpy pandas matplotlib pillow scikit-learn gdown
```

The data acquisition cell also installs `unrar` when extracting a RAR archive. The dataset does not need to be uploaded to GitHub to use the notebook.

New notebook runs generate filenames with underscores (e.g., `results_summary.csv`, `cm_ViT.png`, `vit_best.pt`), which differ slightly from some filenames in the original results archive. Download the generated results before ending the Colab session if you want to preserve them.

## Limitations and Future Work

- The reported results are based on one dataset, one stratified split and one random seed.
- Only 45 test images per class were used.
- The detected duplicate group was not removed or explicitly kept within a single split; its potential effect should be checked before making strong generalization claims.
- The results do not establish that CNNs outperform Vision Transformers in general.
- Future work could include repeated experiments across different seeds, duplicate-aware splitting, external datasets, higher input resolutions and pretrained Vision Transformers.

## References

- Vasan et al., Heliyon, 2024 — reference approach identified in the project notebook.
- Song and Yan, [NEU Surface Defect Database](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm), Northeastern University.
