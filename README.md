# Image Super Resolution using CNN

A Deep Learning model that enhances low quality blurry images
into sharp high resolution images using Convolutional Neural Networks
trained on the BSD500 benchmark dataset.

## Results

| Metric | Blurry Input | Model Output | Improvement |
|--------|-------------|--------------|-------------|
| PSNR   | 28.94 dB    | 30.60 dB     | **+1.67 dB**  |
| SSIM   | 0.8552      | 0.8961       | **+0.0408**  |

> Model output exceeds the 30 dB industry quality threshold

## Visual Results
![Results](visuals/super_resolution_results.png)

## Tech Stack
Python | PyTorch | NumPy | Matplotlib | scikit-image | Google Colab (T4 GPU)

## Model Architecture

```
Input (blurry image)
        ↓
Conv Layer 1 → 128 filters (9×9 kernel)
        ↓
Conv Layer 2 → 64 filters  (3×3 kernel)
        ↓
Conv Layer 3 → 64 filters  (3×3 kernel)
        ↓
Conv Layer 4 → 64 filters  (3×3 kernel)
        ↓
Conv Layer 5 → 32 filters  (3×3 kernel)
        ↓
Conv Layer 6 → 3 filters   (5×5 kernel)
        ↓
Residual: Output = Input + Learned Enhancement
        ↓
Output (sharp image)
```

**Total parameters:** 69,000+

## Training Details

| Setting | Value |
|---------|-------|
| Dataset | BSD500 (Berkeley Segmentation Dataset) |
| Train images | 200 |
| Val images | 100 |
| Test images | 200 |
| Epochs | 300 |
| Patch size | 128×128 |
| Scale factor | 2x |
| Loss function | L1Loss |
| Optimizer | Adam (lr=0.0001) |
| Scheduler | StepLR (step=50, γ=0.5) |
| Hardware | NVIDIA T4 GPU (Google Colab) |

## Key Techniques

- **Residual Learning** → model learns enhancement difference, not full image reconstruction
- **L1 Loss** → better PSNR optimization compared to MSELoss
- **LR Scheduling** → StepLR reduces learning rate every 50 epochs for fine-tuning
- **Larger patches (128×128)** → gives model more spatial context during training

## Project Structure

```
image-super-resolution/
│
├── data/
│   └── images/
│       ├── train/    ← 200 training images
│       ├── test/     ← 200 test images
│       └── val/      ← 100 validation images
├── visuals/
│   └── super_resolution_results.png  ← before/after comparison
├── model/
│   └── super_res_model.pth           ← trained model weights
└── super_res.ipynb                   ← main notebook
```

## How to Run

### 1. Clone repository
```
git clone https://github.com/jayanthguntuku/image-super-resolution.git
cd image-super-resolution
```

### 2. Install requirements
```
pip install torch torchvision numpy matplotlib scikit-image Pillow
```

### 3. Download dataset
- Go to [BSD500 on Kaggle](https://www.kaggle.com/datasets/balraj98/berkeley-segmentation-dataset-500-bsds500)
- Place images in `data/images/` folder (train/test/val subfolders)

### 4. Run notebook
- Open `super_res.ipynb` in VS Code or Jupyter
- Select Python kernel
- Run all cells top to bottom
