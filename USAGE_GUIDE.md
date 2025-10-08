# ESRGAN Streamlit App - Quick Start Guide

## 🚀 5-Minute Setup

### 1. Clone and Install

```bash
# Clone repository
git clone https://github.com/TechDaDev/esrgan_streamlit.git
cd esrgan_streamlit

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Add Model Checkpoint

```bash
# Create models directory (if not exists)
mkdir -p models

# Copy your trained ESRGAN checkpoint
cp /path/to/esrgan_final.pt models/

# OR download pre-trained model
# wget https://your-model-url/esrgan_final.pt -O models/esrgan_final.pt
```

### 3. Launch App

```bash
streamlit run streamlit_esrgan.py
```

The app opens at `http://localhost:8501`

---

## 📖 Step-by-Step Usage

### Interface Overview

```
┌─────────────────────────────────────────────────────────┐
│  ⚙️ Sidebar (Left)          │  📊 Main Area (Right)      │
│  - Model Settings           │  - Image Upload            │
│  - Inference Settings       │  - Results Display         │
│  - Evaluation Options       │  - Metrics Dashboard       │
└─────────────────────────────────────────────────────────┘
```

### Step 1: Configure Model Settings

In the **sidebar** (left panel):

1. **Checkpoint Path**
   ```
   Default: models/esrgan_final.pt
   Update if your checkpoint is elsewhere
   ```

2. **Model Parameters** (must match training!)
   - `nf` (Number of filters): 48 (default)
   - `nb` (Number of blocks): 11 (default)

3. **Hardware**
   - ✅ Use GPU (if available)
   - ❌ Use CPU (slower, but works without CUDA)

### Step 2: Configure Inference Settings

1. **Max Image Dimension**: 1024 (default)
   - Larger images are downscaled to this size
   - Prevents GPU out-of-memory errors
   - Adjust based on your GPU memory:
     - 4GB GPU: 512-768
     - 8GB GPU: 1024
     - 16GB+ GPU: 2048

### Step 3: Upload Images

**Main area** (right panel):

1. **Noisy Image** (Required)
   - Click "Browse files" under "📤 Upload Noisy Image"
   - Select your noisy ultrasound image
   - Formats: PNG, JPG, JPEG, BMP, TIF, TIFF

2. **Ground Truth** (Optional)
   - Upload clean reference image
   - Enables PSNR, SSIM, SNR metrics
   - Not required for denoising

### Step 4: Enhance Image

1. Click **"🚀 Enhance Image"** button
2. Wait for processing:
   - GPU: ~0.5-2 seconds
   - CPU: ~2-10 seconds (depends on image size)
3. View progress in status bar

### Step 5: View Results

#### Visual Comparison
- Side-by-side display:
  - **Left**: Original noisy image
  - **Middle**: ESRGAN enhanced image
  - **Right**: Ground truth (if provided)

#### Quality Metrics Dashboard

**With Ground Truth**:
```
┌─────────────────┬─────────────────┬─────────────────┐
│  🎯 PSNR        │  📊 Variance    │  🧮 Entropy     │
│  30.96 dB       │  0.0421         │  7.23 bits      │
│  +8.51 dB       │                 │                 │
├─────────────────┼─────────────────┼─────────────────┤
│  📐 SSIM        │  ✨ Contrast    │  🔇 Noise Red.  │
│  0.8165         │  0.2134         │  42.3 dB        │
│  +0.074         │                 │                 │
├─────────────────┼─────────────────┼─────────────────┤
│  📡 SNR         │  🔍 Edge Str.   │                 │
│  28.45 dB       │  0.1876         │                 │
└─────────────────┴─────────────────┴─────────────────┘
```

**Without Ground Truth**:
```
┌─────────────────┬─────────────────┐
│  📊 Variance    │  🧮 Entropy     │
│  0.0421         │  7.23 bits      │
├─────────────────┼─────────────────┤
│  ✨ Contrast    │  🔇 Noise Red.  │
│  0.2134         │  42.3 dB        │
├─────────────────┼─────────────────┤
│  🔍 Edge Str.   │                 │
│  0.1876         │                 │
└─────────────────┴─────────────────┘
```

#### Metric Interpretation

Expand **"📖 Metric Explanations"** for detailed descriptions.

### Step 6: Download Results

Two download buttons appear after enhancement:

1. **⬇️ Download Enhanced Image**
   - PNG format
   - Original resolution
   - Filename: `enhanced_ultrasound.png`

2. **⬇️ Download Comparison Plot**
   - High-res comparison visualization
   - PNG format, 150 DPI
   - Filename: `comparison.png`

---

## 🎯 Common Workflows

### Workflow 1: Quick Denoising (No Ground Truth)

```
1. Upload noisy image
2. Click "Enhance Image"
3. Download enhanced result
⏱️ Time: <1 minute
```

### Workflow 2: Quality Evaluation (With Ground Truth)

```
1. Upload noisy image
2. Upload ground truth image
3. Enable "Show Quality Metrics"
4. Click "Enhance Image"
5. Review metrics dashboard
6. Download results
⏱️ Time: 1-2 minutes
```

### Workflow 3: Detailed Analysis

```
1. Upload both images
2. Enable all display options:
   ✅ Show Quality Metrics
   ✅ Show Comparison Plot
   ✅ Show Histogram Analysis
3. Click "Enhance Image"
4. Analyze:
   - Visual comparison
   - Metric values
   - Histogram distributions
5. Download enhanced image + comparison plot
⏱️ Time: 2-3 minutes
```

---

## 💡 Tips & Best Practices

### Image Quality Tips

✅ **DO**:
- Use images similar to training data
- Stick to grayscale ultrasound images
- Keep resolution reasonable (256-1024px)
- Ensure good image quality (not too corrupted)

❌ **DON'T**:
- Use color images (will be converted to grayscale)
- Upload extremely large images (>2048px) without downscaling
- Expect good results on non-medical images
- Mix different imaging modalities

### Performance Tips

**GPU Memory Issues** (Out of Memory errors):
1. Reduce "Max Image Dimension" to 512 or 768
2. Disable GPU and use CPU
3. Close other GPU-intensive applications
4. Restart the Streamlit app

**Slow Processing**:
1. Enable GPU if available
2. Reduce image dimensions
3. Close unused browser tabs
4. Use smaller checkpoint (if available)

### Model Configuration Tips

**If you get loading errors**:
1. Verify `nf` and `nb` match your model
   - Check training logs/config
   - Common configs:
     - Small: nf=32, nb=7
     - Medium: nf=48, nb=11 (default)
     - Large: nf=64, nb=23

2. Check checkpoint format:
   ```python
   # Test in Python:
   import torch
   ckpt = torch.load('models/esrgan_final.pt', map_location='cpu')
   print(ckpt.keys())  # Should see 'G', 'D', 'args' or 'model_g', etc.
   ```

---

## 🔧 Troubleshooting

### Issue: "Checkpoint not found"

**Solution**:
```bash
# Check file exists
ls -l models/esrgan_final.pt

# Update path in sidebar if different location
```

### Issue: "Model loading failed"

**Cause**: `nf`/`nb` mismatch

**Solution**:
1. Check training configuration
2. Update sidebar parameters
3. Common configs:
   - Lightweight: nf=32, nb=7
   - Standard: nf=48, nb=11
   - Full: nf=64, nb=23

### Issue: "CUDA out of memory"

**Solutions** (try in order):
1. Reduce "Max Image Dimension" to 512
2. Disable GPU (use CPU)
3. Restart app: `Ctrl+C` then `streamlit run streamlit_esrgan.py`
4. Reduce image size before upload

### Issue: "No module named 'streamlit'"

**Solution**:
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: App is very slow

**Solutions**:
1. Enable GPU if not already enabled
2. Check GPU utilization: `nvidia-smi` (should show Python process)
3. Reduce image dimensions
4. Close other applications
5. Check CPU/RAM usage

---

## 📊 Understanding Metrics

### Quick Reference

| Metric | Best Value | Meaning | Good Threshold |
|--------|------------|---------|----------------|
| PSNR | Higher | Pixel accuracy | >30 dB |
| SSIM | Higher (max 1.0) | Structural similarity | >0.90 |
| SNR | Higher | Signal vs noise | >25 dB |
| Variance | Balanced | Detail level | 0.03-0.08 |
| Contrast | Higher | Dynamic range | >0.15 |
| Edge Strength | Higher | Sharpness | >0.10 |
| Entropy | Higher | Information | >6.0 bits |

### Metric Relationships

**Good Enhancement Shows**:
- ↑ PSNR increase
- ↑ SSIM increase  
- ↑ SNR increase
- ↓ Noise variance decrease
- ↑ Edge strength (sharper)
- ↑ Entropy (more detail)

**Over-smoothing Shows**:
- ↓ Too low variance
- ↓ Low entropy
- ↓ Weak edges
- ⚠️ May have high PSNR but poor visual quality

---

## 🎓 Advanced Usage

### Custom Checkpoint Paths

```python
# In sidebar:
Checkpoint Path: /path/to/your/custom_model.pt
```

### Multiple Models

Compare different models:
1. Run first model → Download results
2. Change checkpoint path
3. Upload same image
4. Run second model → Download results
5. Compare downloaded images

### Batch Processing

For multiple images, use command-line tools:

```bash
# See examples/batch_process.py (coming soon)
```

---

## 🆘 Getting Help

1. **Check Documentation**
   - This guide
   - Main README.md
   - models/README.md

2. **Common Issues**
   - See Troubleshooting section above

3. **GitHub Issues**
   - Report bugs: [Issues](https://github.com/TechDaDev/esrgan_streamlit/issues)
   - Feature requests welcome

4. **Contact**
   - GitHub: @TechDaDev
   - Open an issue for questions

---

## 📝 Keyboard Shortcuts

- `Ctrl+R` / `Cmd+R`: Rerun app
- `Ctrl+C`: Stop app (in terminal)
- `C` (in app): Clear cache

---

## 🔄 Updates

Check for updates:
```bash
cd esrgan_streamlit
git pull origin main
pip install -r requirements.txt --upgrade
```

---

**Happy Denoising! 🎉**
