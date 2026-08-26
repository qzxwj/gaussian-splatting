# Change-Splatting T&T Train Scene - Complete Workflow Guide

This guide walks you through training the DBSCAN+Polynomial grouping method on Tanks&Temples train scene and comparing with the baseline from gaussian-splatting.

---

## 📊 Overview

**What we're doing:**
1. Train change-splatting with DBSCAN+Polynomial grouping (GPU 7)
2. Compare results with original gaussian-splatting baseline
3. Generate professional visualization with 3 panels: Loss, Gaussians, PSNR

---

## 🚀 Quick Start Commands

### Step 1: Run Training
```bash
cd /mnt/dataset/lsh/xwj/change-splatting
chmod +x run_train_dbscan_tandt.sh
./run_train_dbscan_tandt.sh
```

**Expected output directory:** `outputs/tandt_train_dbscan_<timestamp>/`

Training takes approximately 30 minutes to 1 hour depending on GPU speed.

---

### Step 2: Generate Comparison Plot (After Training Completes)

Find your trained model directory:
```bash
ls -lah outputs/tandt_train_dbscan_* | tail -5
```

Then run comparison:
```bash
./run_comparison.sh \
    /mnt/dataset/lsh/xwj/gaussian-splatting/outputs/tandt/train_seed0 \
    outputs/tandt_train_dbscan_20260825_222027
```

**Output location:** `results/comparison/comparison_baseline_vs_dbscan.png`

---

## 📁 Data Locations

- **Tanks&Temples train data:** `/home/lsh/Data/xwj/data/tandt/train/`
- **Baseline results:** `/mnt/dataset/lsh/xwj/gaussian-splatting/outputs/tandt/train_seed0/`

---

## 🎨 Visualization Legend

The generated plot shows three panels side-by-side:

| Panel | Description | Interpretation |
|-------|-------------|----------------|
| **(a) Training Loss** | Raw loss (faint lines) + smoothed trend (bold lines) | Lower is better. Shows optimization progress. |
| **(b) Number of Gaussians** | Model size over iterations | Similar convergence indicates comparable memory usage. |
| **(c) PSNR vs Iteration** | Quality metric improvement | Higher is better. Shows rendering quality growth. |

**Colors:**
- 🟠 **Orange (#FF8C00)**: Baseline (original gaussian-splatting)
- 🟣 **Purple (#4B0082)**: DBSCAN+Polynomial (new method)

---

## 🔧 Configuration Details

### Training Parameters
```bash
--eps_s_mode knn_median                # eps_s = 4 * median 4-NN distance
--eps_direction 0.2                    # 1 - (dot + 1) / 2 after sign alignment
--eps_color 0.15                       # RGB Euclidean distance
--min_samples 8                        # DBSCAN core threshold
--mse_threshold 0.03                   # combined MSE in per-cluster [0, 1]
--s_min 100                            # SketchGS clusters smaller than this become PatchGS
--iterations 30000                     # Total training steps
```

### Smoothing Window
All plots use a moving average window of **500 iterations** for smooth trends.

---

## ⚠️ Troubleshooting

### Issue: "train_log.csv not found"
**Solution:** Wait for training to complete. The file is created at the end.

### Issue: Permission denied on scripts
**Solution:** 
```bash
chmod +x run_train_dbscan_tandt.sh run_comparison.sh
```

### Issue: CUDA device not available
**Solution:** Check if GPU 7 has sufficient free memory:
```bash
nvidia-smi | grep -A 1 "GPU 7"
```

---

## 📈 Expected Results

Based on typical performance:
- **Final PSNR**: ~25-30 dB
- **Gaussian count**: 1M-2M points at convergence
- **Loss decrease**: From ~0.3 to <0.1 by iteration 30k

Both methods should converge to similar final metrics if the data is well-structured.

---

## 📝 Next Steps After Training

1. ✅ View the comparison plot in any image viewer
2. ✅ Analyze which method converges faster
3. ✅ Check if PSNR curves are similar or divergent
4. ✅ Consider running additional scenes for statistical significance

---

## 🛠 Technical Notes

- Current training CSV files contain: `iteration`, `loss`, `l1`, `n_gaussians`, `n_sketchgs`, `n_clusters`, `psnr`
- The plotting script also accepts the older `l1_loss` and `num_gaussians` column names
- Plots saved at 150 DPI resolution for publication-quality output

---

## Contact & Issues

If you encounter any issues during training or plotting, please check:
1. Sufficient GPU memory (check `nvidia-smi`)
2. Correct data paths
3. Dependencies installed (`scikit-learn`, `scipy`, `matplotlib`)

Happy training! 🚀
