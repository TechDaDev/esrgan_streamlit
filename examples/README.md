# Example Images

This directory contains example ultrasound images for testing the ESRGAN denoising app.

## Structure

```
examples/
├── noisy/          # Noisy ultrasound images
│   └── sample_noisy_1.png
└── clean/          # Ground truth clean images (optional)
    └── sample_clean_1.png
```

## Usage

1. **Testing the App**: Use these images to quickly test the denoising functionality
2. **Benchmarking**: Compare results with ground truth images
3. **Demonstrations**: Show the app's capabilities

## Adding Your Own Examples

You can add your own ultrasound images here:

```bash
# Add a noisy image
cp /path/to/your/noisy_ultrasound.png examples/noisy/

# Add corresponding ground truth
cp /path/to/your/clean_ultrasound.png examples/clean/
```

## Image Requirements

- **Format**: PNG, JPG, or TIFF
- **Color**: Grayscale (1-channel) or RGB (will be converted)
- **Size**: Any size (will be auto-padded to multiples of 16)
- **Recommended**: 256×256 to 1024×1024 pixels

## Quick Test

```bash
# Launch the app
streamlit run streamlit_esrgan.py

# Upload an example image from this directory
# Click "Browse files" → Select examples/noisy/sample_noisy_1.png
```

---

**Note**: Example images are not included by default. Add your own test images or contact the repository owner for sample datasets.
