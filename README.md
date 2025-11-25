# Robustness of Haar Wavelet Features to Camera Sensor Line Artifacts

## Overview

This repository contains research investigating the **robustness of Discrete Wavelet Transform (DWT) features** to common camera sensor defects, specifically small, bright, red line artifacts. These artifacts frequently appear due to sensor column/row noise, hot pixels, or communication errors.

## Research Question

Does the presence of simulated red line artifacts cause statistically significant changes (>5% threshold) in key DWT statistical features extracted from the **Haar wavelet (db1) at Level 2 decomposition**?

## Motivation

Image feature stability is critical in computer vision systems, particularly in industrial and scientific applications where hardware defects can affect image quality. Understanding how robust feature extraction methods are to these artifacts helps build more reliable systems.

## Methodology

### Feature Extraction

The analysis uses `pywt.wavedec2` with the following parameters:
- **Wavelet**: Haar (`db1`)
- **Decomposition Levels**: 2

### Features Analyzed

| Feature Name | Subband | Calculation | Significance |
|--------------|---------|-------------|--------------|
| `dwt_ll_ent` | LL₂ (Approximation) | ln(Σ(LL₂)²) | Measures overall brightness/smoothness. Expected minimal impact from sparse artifacts. |
| `dwt_l2_hh_ent` | HH₂ (Diagonal Detail) | ln(Σ(HH₂)²) | Measures energy in diagonal edges and fine details. |
| `dwt_l2_hh_grms` | HH₂ (Diagonal Detail) | √(mean((HH₂)²)) | RMS magnitude of high-frequency components. Most sensitive to abrupt changes. |

### Artifact Simulation

The `simulate_red_lines` function draws thin (~1 pixel) lines with maximum red intensity (BGR: 0,0,255) on grayscale images:

```python
LINE_COORDS_TO_SIMULATE = [
    ((100, 500), (450, 500)),   # Horizontal line
    ((400, 500), (400, 600)),   # Vertical line
]
```

### Robustness Metric

Absolute percentage change is calculated for each feature:

```
Δ = |F_lines - F_clean| / F_clean × 100
```

**Robustness Threshold**: 5.0%
- Δ ≥ 5.0% → FAILED (significant sensitivity)
- Δ < 5.0% → PASSED (robust)

## Results

### Test Dataset
- **Images tested**: 7 files (138.jpg to 144.jpg)
- **Status**: All images passed robustness check ✓

### Key Findings

| Image | Status | Δ dwt_ll_ent (%) | Δ dwt_l2_hh_ent (%) | Δ dwt_l2_hh_grms (%) |
|-------|--------|------------------|---------------------|----------------------|
| 144.jpg | ✓ | 0.00 | 0.01 | **0.05** |
| 143.jpg | ✓ | 0.00 | 0.01 | **0.05** |
| 138.jpg | ✓ | 0.00 | 0.01 | **0.06** |
| 142.jpg | ✓ | 0.00 | 0.01 | **0.06** |
| 141.jpg | ✓ | 0.00 | 0.01 | **0.05** |
| 140.jpg | ✓ | 0.00 | 0.01 | **0.05** |
| 139.jpg | ✓ | 0.00 | 0.01 | **0.06** |

**Maximum observed change**: 0.06% (well below 5% threshold)

## Analysis

### Why Haar Wavelets Are Robust

1. **Sparsity**: Artifacts are extremely sparse (few pixels) compared to total image size. While generating strong local responses, they minimally affect total energy summation across the entire subband.

2. **Haar Properties**: The Haar wavelet excels at capturing step-edge changes but when lines are thin and sparse, their contribution to downsampled and pooled LL₂ or HH₂ subbands remains minor.

### Feature Sensitivity

- **Most affected**: `dwt_l2_hh_grms` (max 0.06%) - correctly captures artifacts in high-frequency detail subbands
- **Most stable**: `dwt_ll_ent` (0.00-0.01%) - low-frequency content remains virtually unchanged

## Conclusion

Haar wavelet DWT features (Log-Energy and GRMS at Level 2) demonstrate **high robustness** to small, simulated red line artifacts mimicking camera sensor defects. The maximum observed change was 0.06%, significantly below the 5% tolerance level.

**Practical Implication**: Computer vision algorithms using these DWT features can operate reliably even when input images contain minor, sparse line noise from hardware issues.

## Files

- `if red line affect haar checker.py` - Main experimental notebook
- Images 138.jpg to 144.jpg - Test dataset

## Requirements

```python
import cv2
import numpy as np
import pywt
```

## Usage

Run the notebook to reproduce the experiment on your own images. Modify `LINE_COORDS_TO_SIMULATE` to test different artifact patterns.

## License

   This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this research or methodology in your work, please cite this repository:
```bibtex
@software{haar-wavelet-robustness-study-2025,
  author = {Prakhar Prasun},
  title = {Robustness of Haar Wavelet Features to Camera Sensor Line Artifacts},
  url = {https://github.com/Prakharprasun/haar-wavelet-robustness-study},
  year = {2025},
  note = {Experimental validation showing <0.06\% feature change for sparse line artifacts}
}
```

For academic papers, you may also reference this as:

> Prakhar Prasun. (2025). Robustness of Haar Wavelet Features to Camera Sensor Line Artifacts. 
> GitHub repository: https://github.com/Prakharprasun/haar-wavelet-robustness-study

---

**Note**: For artifacts to significantly affect DWT features (>5% change), they would need to cover a much larger area of the image.
