# Models Directory

This directory should contain your trained ESRGAN model checkpoint(s).

## Quick Start

Place your trained model checkpoint here:

```bash
models/
└── esrgan_final.pt  # Your trained ESRGAN checkpoint
```

## Model Requirements

- **Format**: PyTorch checkpoint (`.pt` or `.pth`)
- **Size**: ~29MB (for nf=48, nb=11 configuration)
- **Architecture**: ESRGAN_G with matching `nf` and `nb` parameters

## Checkpoint Structure

The checkpoint should contain one of these formats:

1. **Training checkpoint**:
   ```python
   {
       'G': state_dict,      # Generator state dict
       'D': state_dict,      # Discriminator state dict (optional for inference)
       'args': {...}         # Training arguments (optional)
   }
   ```

2. **Simple format**:
   ```python
   {
       'model_g': state_dict  # Generator state dict
   }
   ```

3. **Direct state dict**:
   ```python
   state_dict  # Just the model parameters
   ```

## Getting a Model

### Option 1: Use Pre-trained Model
Download from the releases page (coming soon)

### Option 2: Train Your Own
See the main README for training instructions

### Option 3: Contact
Request a pre-trained checkpoint via GitHub Issues

## Checkpoint Path Configuration

Update the checkpoint path in the Streamlit app sidebar:
- Default: `models/esrgan_final.pt`
- Custom: Any path to your `.pt` file

## Model Parameters

Make sure your model configuration matches:
- **nf** (Number of filters): Default 48
- **nb** (Number of blocks): Default 11
- **scale**: 1 (denoising mode)
- **use_tanh**: True

These must match your training configuration!

---

**Note**: Model checkpoints are not included in the repository due to size constraints. Please add your own trained model or request access to pre-trained weights.
