# Model Architecture Overview

**Task:** Gesture recognition — 11 classes (1, 2, 3, 4, 5, Fist, Love, Ok, Rock On, Thumb Down, Thumb Up)  
**Strategy:** Transfer learning from ImageNet with partial fine-tuning  
**Input:** RGB images resized to 224 × 224

**Colour key used in all diagrams**

| Colour | Meaning |
|--------|---------|
| 🔴 Red | Frozen — ImageNet weights kept, no gradient flows |
| 🟢 Green | Fine-tuned — weights updated on gesture data |

---

## 1. ResNet-18

A residual network that solves the vanishing gradient problem by adding shortcut (skip) connections around every pair of conv layers. Lighter than ResNet-50 and better suited to ~10 k training images.

**Freeze boundary:** stem + `layer1` frozen → `layer2`, `layer3`, `fc` fine-tuned.  
`layer4` is also frozen; the mid-network layers carry enough task-specific signal at this dataset size.

```mermaid
flowchart TD
    IN([Input\n3 × 224 × 224])
    STEM["Stem\nConv 7×7 s=2, BN, ReLU, MaxPool\n→ 64 × 56 × 56"]
    L1["Layer 1 — 2× BasicBlock\n64 ch  |  56 × 56"]
    L2["Layer 2 — 2× BasicBlock\n128 ch  |  28 × 28"]
    L3["Layer 3 — 2× BasicBlock\n256 ch  |  14 × 14"]
    L4["Layer 4 — 2× BasicBlock\n512 ch  |  7 × 7"]
    HEAD["Global AvgPool → FC\n512 → 11"]
    OUT([Predictions])

    IN --> STEM --> L1 --> L2 --> L3 --> L4 --> HEAD --> OUT

    style STEM fill:#f4a7a7,stroke:#c00,color:#000
    style L1   fill:#f4a7a7,stroke:#c00,color:#000
    style L2   fill:#a7f4b8,stroke:#0a0,color:#000
    style L3   fill:#a7f4b8,stroke:#0a0,color:#000
    style L4   fill:#f4a7a7,stroke:#c00,color:#000
    style HEAD fill:#a7f4b8,stroke:#0a0,color:#000
```

### BasicBlock (the repeating unit inside each layer)

```
        Input
          │
    ┌─────┴─────┐
    │           │ (shortcut)
  3×3 Conv      │  ← if channels change:
    BN           │     1×1 Conv + BN
   ReLU          │
  3×3 Conv      │
    BN           │
    └─────┬─────┘
         Add
        ReLU
          │
        Output
```

The shortcut means gradients flow directly to early layers without vanishing, enabling stable training of deeper stacks.

---

## 2. EfficientNet-B0

Uses **compound scaling** — width, depth, and resolution are scaled together by a single coefficient. B0 is the smallest member of the family, yet outperforms ResNet-50 at a fraction of the parameters. The core block (MBConv) combines depthwise separable convolutions with a Squeeze-and-Excitation (SE) gate.

**Freeze boundary:** `features[0:3]` (stem + 2 MBConv stages) frozen → `features[3:]` + `classifier` fine-tuned.

```mermaid
flowchart TD
    IN([Input\n3 × 224 × 224])
    S0["Stage 0 — Stem\nConv 3×3 s=2, BN, SiLU\n→ 32 × 112 × 112"]
    S1["Stage 1 — MBConv1 3×3 ×1\n32 → 16  |  112 × 112"]
    S2["Stage 2 — MBConv6 3×3 ×2\n16 → 24  |  56 × 56"]
    S3["Stage 3 — MBConv6 5×5 ×2\n24 → 40  |  28 × 28"]
    S4["Stage 4 — MBConv6 3×3 ×3\n40 → 80  |  14 × 14"]
    S5["Stage 5 — MBConv6 5×5 ×3\n80 → 112  |  14 × 14"]
    S6["Stage 6 — MBConv6 5×5 ×4\n112 → 192  |  7 × 7"]
    S7["Stage 7 — MBConv6 3×3 ×1\n192 → 320  |  7 × 7"]
    S8["Stage 8 — Head Conv\n320 → 1280  |  7 × 7"]
    CLS["AvgPool → Dropout → FC\n1280 → 11"]
    OUT([Predictions])

    IN --> S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> CLS --> OUT

    style S0  fill:#f4a7a7,stroke:#c00,color:#000
    style S1  fill:#f4a7a7,stroke:#c00,color:#000
    style S2  fill:#f4a7a7,stroke:#c00,color:#000
    style S3  fill:#a7f4b8,stroke:#0a0,color:#000
    style S4  fill:#a7f4b8,stroke:#0a0,color:#000
    style S5  fill:#a7f4b8,stroke:#0a0,color:#000
    style S6  fill:#a7f4b8,stroke:#0a0,color:#000
    style S7  fill:#a7f4b8,stroke:#0a0,color:#000
    style S8  fill:#a7f4b8,stroke:#0a0,color:#000
    style CLS fill:#a7f4b8,stroke:#0a0,color:#000
```

### MBConv Block (the repeating unit)

```
        Input
          │
    ┌─────┴──────┐
    │            │ (shortcut, only if
  1×1 Conv        │  same ch & stride=1)
  Expand           │
   BN, SiLU        │
  k×k DW Conv      │  ← depthwise: one filter per channel
   BN, SiLU        │
   SE Gate          │  ← squeeze: pool → FC → FC → scale
  1×1 Conv         │
  Project           │
    BN             │
    └─────┬────────┘
         Add
          │
        Output
```

---

## 3. MobileNet-V3-Small

Designed for mobile/edge inference. Uses **depthwise separable convolutions** (factoring a full conv into depthwise + pointwise steps) to cut FLOP count. V3 adds hard-swish activations and an SE gate in selected blocks, tuned via neural architecture search.

**Freeze boundary:** `features[0:4]` (stem + 3 InvertedResidual blocks) frozen → `features[4:]` + `classifier` fine-tuned.

```mermaid
flowchart TD
    IN([Input\n3 × 224 × 224])
    F0["features 0 — Stem\nConv 3×3 s=2  3 → 16\n→ 16 × 112 × 112"]
    F1["features 1 — InvRes k3, RE\n16 → 16  |  56 × 56"]
    F2["features 2 — InvRes k3, RE s=2\n16 → 24  |  56 × 56"]
    F3["features 3 — InvRes k3, RE\n24 → 24  |  28 × 28"]
    F4["features 4 — InvRes k5, HS, SE s=2\n24 → 40  |  14 × 14"]
    F5["features 5–8 — InvRes k5, HS, SE\n40 → 48"]
    F9["features 9–11 — InvRes k5, HS, SE s=2\n48 → 96  |  7 × 7"]
    F12["features 12 — Conv\n96 → 576  |  7 × 7"]
    CLS["AvgPool → FC 576→1024 → FC\n1024 → 11"]
    OUT([Predictions])

    IN --> F0 --> F1 --> F2 --> F3 --> F4 --> F5 --> F9 --> F12 --> CLS --> OUT

    style F0  fill:#f4a7a7,stroke:#c00,color:#000
    style F1  fill:#f4a7a7,stroke:#c00,color:#000
    style F2  fill:#f4a7a7,stroke:#c00,color:#000
    style F3  fill:#f4a7a7,stroke:#c00,color:#000
    style F4  fill:#a7f4b8,stroke:#0a0,color:#000
    style F5  fill:#a7f4b8,stroke:#0a0,color:#000
    style F9  fill:#a7f4b8,stroke:#0a0,color:#000
    style F12 fill:#a7f4b8,stroke:#0a0,color:#000
    style CLS fill:#a7f4b8,stroke:#0a0,color:#000
```

`RE` = ReLU · `HS` = Hard-Swish · `SE` = Squeeze-and-Excitation · `s=2` = stride 2 (spatial downsampling)

---

## 4. AlexNet

The 2012 ImageNet winner that started the deep learning era. Five conv layers followed by three large FC layers. Included here as a historical baseline — its oversized FC head (4 096 → 4 096 → N) is the main weakness for small datasets even with the backbone frozen.

**Freeze boundary:** `features[0:6]` (conv1 + conv2) frozen → `features[6:]` (conv3–5) + `classifier` fine-tuned.

```mermaid
flowchart TD
    IN([Input\n3 × 224 × 224])
    C1["Conv1  11×11 s=4 → 64\nReLU, MaxPool\n→ 64 × 27 × 27"]
    C2["Conv2  5×5 → 192\nReLU, MaxPool\n→ 192 × 13 × 13"]
    C3["Conv3  3×3 → 384\nReLU\n→ 384 × 13 × 13"]
    C4["Conv4  3×3 → 256\nReLU\n→ 256 × 13 × 13"]
    C5["Conv5  3×3 → 256\nReLU, MaxPool\n→ 256 × 6 × 6"]
    FC["FC 9216→4096 → FC 4096→4096\nDropout × 2, ReLU × 2"]
    OUT_FC["FC 4096 → 11"]
    OUT([Predictions])

    IN --> C1 --> C2 --> C3 --> C4 --> C5 --> FC --> OUT_FC --> OUT

    style C1    fill:#f4a7a7,stroke:#c00,color:#000
    style C2    fill:#f4a7a7,stroke:#c00,color:#000
    style C3    fill:#a7f4b8,stroke:#0a0,color:#000
    style C4    fill:#a7f4b8,stroke:#0a0,color:#000
    style C5    fill:#a7f4b8,stroke:#0a0,color:#000
    style FC    fill:#a7f4b8,stroke:#0a0,color:#000
    style OUT_FC fill:#a7f4b8,stroke:#0a0,color:#000
```

---

## Freeze Boundary Summary

| Model | Frozen (early) | Fine-tuned |
|-------|---------------|------------|
| ResNet-18 | stem, layer1, layer4 | layer2, layer3, fc |
| EfficientNet-B0 | features[0:3] — stem + 2 MBConv stages | features[3:] + classifier |
| MobileNet-V3-Small | features[0:4] — stem + 3 InvRes blocks | features[4:] + classifier |
| AlexNet | features[0:6] — conv1 + conv2 | features[6:] (conv3–5) + classifier |

---

## Optimizer & Training Configuration

| Setting | Value |
|---------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 2 epochs) |
| Scheduled on | Val macro accuracy |
| Loss | CrossEntropyLoss (label smoothing 0.1) |
| Batch size | 32 |
| Max epochs | 30 |
| Early stopping | patience 5 epochs (val macro accuracy) |
| Input size | 224 × 224 |
| Normalisation | ImageNet mean/std |
