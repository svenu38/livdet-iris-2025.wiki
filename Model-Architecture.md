# Model Architecture

## Backbone: Vision Transformer (DINOv2 / CLIP-ViT)

We use pretrained **foundation models** as the feature extractor:
- **DINOv2-ViT-B14** or **CLIP-ViT-L14**
- These models are frozen or fine-tuned on the LivDet-Iris datasets
- Extract robust patch-level features from near-infrared iris images

### Pros:
- Excellent generalization across datasets
- Rich token-level attention for irregular patterns (e.g., contact lenses, GANs)

---

## Attention-Guided Head + Pixel-wise Binary Supervision (PBS)

### Supervision Strategy:
- Pixel-wise binary mask head inspired by A-PBS (LivDet-Iris 2023 winner)
- Learn spatial location of spoof traces (e.g., around the pupil, boundaries)

### Structure:
- MLP + Conv2D head with:
  - Attention mechanism (multi-scale or squeeze-excite)
  - Supervision from both global and pixel-wise predictions

---

## Full Model Flow:

1. **Input image** (224×224 grayscale or RGB)
2. **Backbone** (DINOv2 / CLIP-ViT)
3. **Feature tokens**
4. **PBS Attention Head**
5. **Binary prediction**: score in range [0, 100]

---

## Loss Function

We combine multiple loss components:

- **Binary Cross-Entropy (BCE)** — for binary spoof/live label
- **SmoothL1 Loss** — for pixel supervision
- Optionally:
  - **Focal Loss** to address class imbalance
  - **ArcFace or AMSoftmax** to enforce angular margin in the embedding space

```python
TotalLoss = 0.8 * BCE + 0.2 * SmoothL1
