"""
ESRGAN Ultrasound Denoising - Streamlit Inference & Evaluation App
Loads trained ESRGAN model and provides interactive enhancement with quality metrics
"""
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import io
from pathlib import Path
import matplotlib.pyplot as plt
import time

# -------------------------
# Model Architecture (must match training)
# -------------------------
class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf,     gc, 3,1,1); self.l1 = nn.LeakyReLU(0.2, True)
        self.conv2 = nn.Conv2d(nf+gc,  gc, 3,1,1); self.l2 = nn.LeakyReLU(0.2, True)
        self.conv3 = nn.Conv2d(nf+2*gc,gc, 3,1,1); self.l3 = nn.LeakyReLU(0.2, True)
        self.conv4 = nn.Conv2d(nf+3*gc,gc, 3,1,1); self.l4 = nn.LeakyReLU(0.2, True)
        self.conv5 = nn.Conv2d(nf+4*gc,nf, 3,1,1)

    def forward(self, x):
        x1 = self.l1(self.conv1(x))
        x2 = self.l2(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.l3(self.conv3(torch.cat([x, x1, x2], 1)))
        x4 = self.l4(self.conv4(torch.cat([x, x1, x2, x3], 1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], 1))
        return x5 * 0.2 + x

class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf,gc)
        self.rdb2 = ResidualDenseBlock(nf,gc)
        self.rdb3 = ResidualDenseBlock(nf,gc)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x

class ESRGAN_G(nn.Module):
    def __init__(self, scale=1, nf=64, nb=23, gc=32, grad_ckpt=False, use_tanh=True):
        super().__init__()
        self.scale = scale
        self.grad_ckpt = grad_ckpt
        self.use_tanh = use_tanh
        self.conv_first = nn.Conv2d(1, nf, 3,1,1)
        self.blocks = nn.ModuleList([RRDB(nf,gc) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3,1,1)

        ups = []
        if scale > 1:
            n_up = int(np.log2(scale))
            for _ in range(n_up):
                ups += [nn.Conv2d(nf, nf*4, 3,1,1), nn.PixelShuffle(2), nn.LeakyReLU(0.2, True)]
        self.ups = nn.Sequential(*ups) if ups else nn.Identity()

        self.hr_conv = nn.Conv2d(nf, nf, 3,1,1)
        self.conv_last = nn.Conv2d(nf, 1, 3,1,1)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk_in = fea
        for blk in self.blocks:
            trunk_in = blk(trunk_in)
        trunk = self.trunk_conv(trunk_in)
        fea = fea + trunk
        fea = self.ups(fea)
        out  = self.conv_last(F.leaky_relu(self.hr_conv(fea), 0.2, True))
        if self.use_tanh:
            return torch.tanh(out)
        return out

# -------------------------
# Metrics
# -------------------------
@torch.no_grad()
def psnr_torch(x, y):
    """Peak Signal-to-Noise Ratio. Higher is better (typically 20-40 dB)"""
    x = (x+1)/2; y = (y+1)/2
    mse = F.mse_loss(x, y, reduction="mean")
    if mse.item() == 0: return torch.tensor(99.0, device=x.device)
    return 20 * torch.log10(torch.tensor(1.0, device=x.device) / torch.sqrt(mse))

def _gauss_kernel(ch, k, sigma=1.5, device="cpu"):
    ax = torch.arange(k, device=device) - k//2
    g = torch.exp(-(ax**2)/(2*sigma*sigma))
    ker = (g[:,None] * g[None,:]); ker /= ker.sum()
    return ker.expand(ch,1,k,k)

@torch.no_grad()
def ssim_torch(x, y, ksize=11, C1=0.01**2, C2=0.03**2):
    """Structural Similarity Index. Range [0,1], higher is better"""
    x = (x+1)/2; y = (y+1)/2
    x = x.float(); y = y.float()
    ch = x.size(1)
    k = _gauss_kernel(ch, ksize, device=x.device).float()
    mu_x = F.conv2d(x, k, padding=ksize//2, groups=ch)
    mu_y = F.conv2d(y, k, padding=ksize//2, groups=ch)
    mu_xx = mu_x * mu_x
    mu_yy = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x = F.conv2d(x*x, k, padding=ksize//2, groups=ch) - mu_xx
    sig_y = F.conv2d(y*y, k, padding=ksize//2, groups=ch) - mu_yy
    sig_xy = F.conv2d(x*y, k, padding=ksize//2, groups=ch) - mu_xy
    ssim_map = ((2*mu_xy + C1)*(2*sig_xy + C2)) / ((mu_xx + mu_yy + C1)*(sig_x + sig_y + C2))
    return ssim_map.mean()

@torch.no_grad()
def compute_variance(x):
    """Output variance - measures detail preservation. Higher = more texture"""
    x = (x+1)/2
    return x.var().item()

@torch.no_grad()
def compute_snr(x, y):
    """Signal-to-Noise Ratio in dB. Higher is better"""
    x = (x+1)/2; y = (y+1)/2
    signal_power = (y**2).mean()
    noise_power = ((x - y)**2).mean()
    if noise_power.item() == 0:
        return torch.tensor(99.0, device=x.device)
    return 10 * torch.log10(signal_power / noise_power)

@torch.no_grad()
def compute_edge_strength(x):
    """Edge strength using Sobel filter. Higher = sharper edges"""
    x = (x+1)/2
    # Sobel kernels
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                           dtype=x.dtype, device=x.device).view(1,1,3,3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                           dtype=x.dtype, device=x.device).view(1,1,3,3)
    
    grad_x = F.conv2d(x, sobel_x, padding=1)
    grad_y = F.conv2d(x, sobel_y, padding=1)
    edge_mag = torch.sqrt(grad_x**2 + grad_y**2)
    return edge_mag.mean().item()

@torch.no_grad()
def compute_entropy(x):
    """Shannon entropy - measures information content. Higher = more detail"""
    x = (x+1)/2
    x_np = (x.cpu().numpy() * 255).astype(np.uint8).flatten()
    hist, _ = np.histogram(x_np, bins=256, range=(0, 256))
    hist = hist[hist > 0]
    prob = hist / hist.sum()
    entropy = -np.sum(prob * np.log2(prob))
    return entropy

@torch.no_grad() 
def compute_contrast(x):
    """RMS contrast. Higher = better contrast"""
    x = (x+1)/2
    mean = x.mean()
    contrast = torch.sqrt(((x - mean)**2).mean())
    return contrast.item()

# -------------------------
# App Functions
# -------------------------
@st.cache_resource
def load_model(checkpoint_path, device, nf=48, nb=11):
    """Load ESRGAN model from checkpoint"""
    model = ESRGAN_G(scale=1, nf=nf, nb=nb, gc=32, grad_ckpt=False, use_tanh=True)
    
    try:
        # Load checkpoint with weights_only=False since we trust our own trained models
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Handle different checkpoint formats
        if 'model_g' in ckpt:
            state_dict = ckpt['model_g']
        elif 'G' in ckpt:
            # Training checkpoint format with 'G', 'D', 'args' keys
            state_dict = ckpt['G']
        elif 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        elif 'generator' in ckpt:
            state_dict = ckpt['generator']
        else:
            # Assume the checkpoint is just the state dict
            state_dict = ckpt
        
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model, True
    except Exception as e:
        return None, str(e)

def preprocess_image(image, max_dim=None):
    """Convert PIL image to tensor, optionally downscale"""
    # Convert to grayscale
    if image.mode != 'L':
        image = image.convert('L')
    
    # Downscale if needed
    if max_dim and (image.width > max_dim or image.height > max_dim):
        ratio = max_dim / max(image.width, image.height)
        new_size = (int(image.width * ratio), int(image.height * ratio))
        image = image.resize(new_size, Image.Resampling.BICUBIC)
    
    # Pad to multiple of 16
    w, h = image.size
    pad_w = (16 - w % 16) % 16
    pad_h = (16 - h % 16) % 16
    
    if pad_w or pad_h:
        padded = Image.new('L', (w + pad_w, h + pad_h), 0)
        padded.paste(image, (0, 0))
        image = padded
    
    # To tensor [-1, 1]
    arr = np.array(image).astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # normalize to [-1, 1]
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    
    return tensor, (w, h)

def tensor_to_pil(tensor, original_size=None):
    """Convert tensor [-1,1] to PIL image"""
    arr = tensor.squeeze().cpu().numpy()
    arr = (arr + 1) / 2  # [-1,1] -> [0,1]
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode='L')
    
    if original_size:
        img = img.crop((0, 0, original_size[0], original_size[1]))
    
    return img

@torch.no_grad()
def enhance_image(model, noisy_tensor, device):
    """Run inference"""
    noisy_tensor = noisy_tensor.to(device)
    enhanced = model(noisy_tensor)
    return enhanced

def compute_all_metrics(noisy, enhanced, clean=None):
    """Compute all quality metrics"""
    metrics = {}
    
    # Always compute (no reference needed)
    metrics['Variance'] = compute_variance(enhanced)
    metrics['Edge Strength'] = compute_edge_strength(enhanced)
    metrics['Entropy'] = compute_entropy(enhanced)
    metrics['Contrast'] = compute_contrast(enhanced)
    
    # Improvement metrics (compare noisy vs enhanced)
    metrics['Noise Reduction (dB)'] = (compute_variance(noisy) - compute_variance(enhanced)) * 100
    
    # Reference metrics (if ground truth available)
    if clean is not None:
        metrics['PSNR'] = psnr_torch(enhanced, clean).item()
        metrics['SSIM'] = ssim_torch(enhanced, clean).item()
        metrics['SNR'] = compute_snr(enhanced, clean).item()
        metrics['PSNR (Noisy)'] = psnr_torch(noisy, clean).item()
        metrics['SSIM (Noisy)'] = ssim_torch(noisy, clean).item()
    
    return metrics

def create_comparison_plot(noisy_img, enhanced_img, clean_img=None):
    """Create side-by-side comparison"""
    if clean_img is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(noisy_img, cmap='gray')
        axes[0].set_title('Noisy Input', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(enhanced_img, cmap='gray')
        axes[1].set_title('ESRGAN Enhanced', fontsize=14, fontweight='bold', color='green')
        axes[1].axis('off')
        
        axes[2].imshow(clean_img, cmap='gray')
        axes[2].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[2].axis('off')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(noisy_img, cmap='gray')
        axes[0].set_title('Noisy Input', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(enhanced_img, cmap='gray')
        axes[1].set_title('ESRGAN Enhanced', fontsize=14, fontweight='bold', color='green')
        axes[1].axis('off')
    
    plt.tight_layout()
    return fig

# -------------------------
# Streamlit App
# -------------------------
st.set_page_config(page_title="ESRGAN Ultrasound Denoising", layout="wide", page_icon="🔬")

st.title("🔬 ESRGAN Ultrasound Denoising & Evaluation")
st.markdown("**Enhanced Super-Resolution GAN for Medical Image Denoising**")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

# Model settings
st.sidebar.subheader("🧠 Model Settings")
checkpoint_path = st.sidebar.text_input(
    "Checkpoint Path",
    value="models/esrgan_final.pt",
    help="Path to the trained ESRGAN model checkpoint (.pt). If empty I'll search common locations."
)

nf = st.sidebar.number_input("Number of Filters (nf)", value=48, min_value=16, max_value=128, step=16,
                              help="Must match training configuration")
nb = st.sidebar.number_input("Number of RRDB Blocks (nb)", value=11, min_value=1, max_value=30,
                              help="Must match training configuration")

use_gpu = st.sidebar.checkbox("Use GPU", value=True, help="Enable CUDA acceleration if available")

# Inference settings
st.sidebar.subheader("🖼️ Inference Settings")
max_inference_dim = st.sidebar.slider(
    "Max Image Dimension",
    min_value=256,
    max_value=2048,
    value=1024,
    step=128,
    help="Downscale images larger than this to avoid OOM"
)

# Evaluation settings
st.sidebar.subheader("📊 Evaluation Settings")
show_metrics = st.sidebar.checkbox("Show Quality Metrics", value=True)
show_comparison = st.sidebar.checkbox("Show Comparison Plot", value=True)
show_histogram = st.sidebar.checkbox("Show Histogram Analysis", value=False)

# Initialize device
device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
st.sidebar.info(f"🖥️ Device: **{device}**")

def resolve_checkpoint_path(user_path: str):
    """Resolve checkpoint path with fallbacks.
    Order:
      1. Explicit user path (if provided and exists)
      2. models/esrgan_final.pt
      3. runs_esrgan_us/ckpts/esrgan_final.pt
      4. esrgan_final.pt in CWD
    Returns (path, tried_paths)
    """
    tried = []
    if user_path and user_path.strip():
        p = Path(user_path.strip())
        tried.append(str(p))
        if p.exists():
            return str(p), tried
    # fallbacks
    candidates = [
        Path("models/esrgan_final.pt"),
        Path("runs_esrgan_us/ckpts/esrgan_final.pt"),
        Path("esrgan_final.pt"),
    ]
    for c in candidates:
        tried.append(str(c))
        if c.exists():
            return str(c), tried
    return None, tried

resolved_path, tried_paths = resolve_checkpoint_path(checkpoint_path)

if not resolved_path:
    st.error("❌ Could not locate a model checkpoint.")
    with st.expander("Paths searched"):
        for p in tried_paths:
            st.write(f"🛑 {p}")
    st.info("Add a checkpoint (e.g. copy to models/esrgan_final.pt) or provide a valid path in the sidebar.")
    st.stop()

if Path(checkpoint_path).expanduser().resolve() != Path(resolved_path).resolve():
    st.sidebar.warning(f"Using fallback checkpoint: {resolved_path}")

with st.spinner(f"Loading ESRGAN model from: {resolved_path}"):
    model, result = load_model(resolved_path, device, nf=nf, nb=nb)

if model is None:
    st.error(f"❌ Failed to load model: {result}")
    st.stop()

st.sidebar.success("✅ Model loaded successfully!")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Noisy Image")
    noisy_file = st.file_uploader(
        "Upload ultrasound image to denoise",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'],
        key='noisy'
    )

with col2:
    st.subheader("📤 Upload Ground Truth (Optional)")
    clean_file = st.file_uploader(
        "Upload clean reference for evaluation metrics",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'],
        key='clean',
        help="Optional: Provide ground truth image to compute PSNR, SSIM, SNR"
    )

if noisy_file is not None:
    # Load images
    noisy_img = Image.open(noisy_file)
    clean_img = Image.open(clean_file) if clean_file else None
    
    st.markdown("---")
    
    # Display input info
    st.info(f"📏 Input size: **{noisy_img.size[0]} × {noisy_img.size[1]}** pixels")
    
    # Process button
    if st.button("🚀 Enhance Image", type="primary", use_container_width=True):
        with st.spinner("Processing... This may take a moment for large images."):
            start_time = time.time()
            
            # Preprocess
            noisy_tensor, orig_size = preprocess_image(noisy_img, max_inference_dim)
            
            # Handle clean image if provided
            clean_tensor = None
            if clean_img:
                # Resize clean to match noisy if needed
                if clean_img.size != (orig_size[0], orig_size[1]):
                    clean_img = clean_img.resize((orig_size[0], orig_size[1]), Image.Resampling.BICUBIC)
                clean_tensor, _ = preprocess_image(clean_img, max_inference_dim)
                clean_tensor = clean_tensor.to(device)
            
            # Enhance
            try:
                enhanced_tensor = enhance_image(model, noisy_tensor, device)
                process_time = time.time() - start_time
                
                # Convert to PIL
                enhanced_img = tensor_to_pil(enhanced_tensor, orig_size)
                
                # Display results
                st.success(f"✅ Enhancement complete in **{process_time:.2f}s**")
                
                # Comparison plot
                if show_comparison:
                    st.markdown("### 📊 Visual Comparison")
                    clean_img_display = clean_img if clean_img else None
                    fig = create_comparison_plot(noisy_img, enhanced_img, clean_img_display)
                    st.pyplot(fig)
                    plt.close()
                
                # Metrics
                if show_metrics:
                    st.markdown("### 📈 Quality Metrics")
                    
                    noisy_tensor_dev = noisy_tensor.to(device)
                    metrics = compute_all_metrics(noisy_tensor_dev, enhanced_tensor, clean_tensor)
                    
                    # Display metrics in columns
                    if clean_tensor is not None:
                        # With reference
                        col_m1, col_m2, col_m3 = st.columns(3)
                        
                        with col_m1:
                            st.metric("🎯 PSNR", f"{metrics['PSNR']:.2f} dB", 
                                     delta=f"+{metrics['PSNR'] - metrics['PSNR (Noisy)']:.2f} dB")
                            st.metric("📐 SSIM", f"{metrics['SSIM']:.4f}",
                                     delta=f"+{metrics['SSIM'] - metrics['SSIM (Noisy)']:.4f}")
                            st.metric("📡 SNR", f"{metrics['SNR']:.2f} dB")
                        
                        with col_m2:
                            st.metric("📊 Variance", f"{metrics['Variance']:.4f}")
                            st.metric("✨ Contrast", f"{metrics['Contrast']:.4f}")
                            st.metric("🔍 Edge Strength", f"{metrics['Edge Strength']:.4f}")
                        
                        with col_m3:
                            st.metric("🧮 Entropy", f"{metrics['Entropy']:.2f} bits")
                            st.metric("🔇 Noise Reduction", f"{metrics['Noise Reduction (dB)']:.2f} dB")
                            st.caption("Higher values indicate better quality")
                    else:
                        # Without reference
                        col_m1, col_m2 = st.columns(2)
                        
                        with col_m1:
                            st.metric("📊 Variance", f"{metrics['Variance']:.4f}")
                            st.metric("✨ Contrast", f"{metrics['Contrast']:.4f}")
                            st.metric("🔍 Edge Strength", f"{metrics['Edge Strength']:.4f}")
                        
                        with col_m2:
                            st.metric("🧮 Entropy", f"{metrics['Entropy']:.2f} bits")
                            st.metric("🔇 Noise Reduction", f"{metrics['Noise Reduction (dB)']:.2f} dB")
                        
                        st.info("💡 Upload a ground truth image to see PSNR, SSIM, and SNR metrics")
                    
                    # Metrics explanation
                    with st.expander("📖 Metric Explanations"):
                        st.markdown("""
                        **Reference-based Metrics** (require ground truth):
                        - **PSNR** (Peak Signal-to-Noise Ratio): Higher is better. Typical range: 20-40 dB
                        - **SSIM** (Structural Similarity): Range [0,1], higher is better. >0.95 is excellent
                        - **SNR** (Signal-to-Noise Ratio): Higher is better. Measures signal strength vs noise
                        
                        **No-reference Metrics**:
                        - **Variance**: Measures detail preservation. Too low = over-smoothing
                        - **Contrast**: RMS contrast. Higher = better dynamic range
                        - **Edge Strength**: Sharpness measure. Higher = sharper edges
                        - **Entropy**: Information content. Higher = more detail/texture
                        - **Noise Reduction**: Variance decrease from input to output
                        """)
                
                # Histogram comparison
                if show_histogram:
                    st.markdown("### 📊 Histogram Analysis")
                    fig_hist, axes = plt.subplots(1, 2 if clean_img is None else 3, figsize=(15, 4))
                    
                    noisy_arr = np.array(noisy_img)
                    enhanced_arr = np.array(enhanced_img)
                    
                    axes[0].hist(noisy_arr.flatten(), bins=50, alpha=0.7, color='red')
                    axes[0].set_title('Noisy Input')
                    axes[0].set_xlabel('Pixel Intensity')
                    axes[0].set_ylabel('Frequency')
                    
                    axes[1].hist(enhanced_arr.flatten(), bins=50, alpha=0.7, color='green')
                    axes[1].set_title('Enhanced Output')
                    axes[1].set_xlabel('Pixel Intensity')
                    axes[1].set_ylabel('Frequency')
                    
                    if clean_img:
                        clean_arr = np.array(clean_img)
                        axes[2].hist(clean_arr.flatten(), bins=50, alpha=0.7, color='blue')
                        axes[2].set_title('Ground Truth')
                        axes[2].set_xlabel('Pixel Intensity')
                        axes[2].set_ylabel('Frequency')
                    
                    plt.tight_layout()
                    st.pyplot(fig_hist)
                    plt.close()
                
                # Download buttons
                st.markdown("### 💾 Download Results")
                col_d1, col_d2 = st.columns(2)
                
                with col_d1:
                    # Save enhanced image to bytes
                    buf = io.BytesIO()
                    enhanced_img.save(buf, format='PNG')
                    buf.seek(0)
                    
                    st.download_button(
                        label="⬇️ Download Enhanced Image",
                        data=buf,
                        file_name="enhanced_ultrasound.png",
                        mime="image/png",
                        use_container_width=True
                    )
                
                with col_d2:
                    if show_comparison and 'fig' in locals():
                        # Save comparison plot
                        buf_plot = io.BytesIO()
                        fig.savefig(buf_plot, format='png', dpi=150, bbox_inches='tight')
                        buf_plot.seek(0)
                        
                        st.download_button(
                            label="⬇️ Download Comparison Plot",
                            data=buf_plot,
                            file_name="comparison.png",
                            mime="image/png",
                            use_container_width=True
                        )
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    st.error("❌ GPU Out of Memory! Try reducing 'Max Image Dimension' in the sidebar or disable GPU.")
                else:
                    st.error(f"❌ Error during enhancement: {str(e)}")
else:
    st.info("👆 Please upload a noisy ultrasound image to begin enhancement")
    
    # Show example
    with st.expander("💡 Tips for Best Results"):
        st.markdown("""
        **Model Requirements:**
        - Ensure `nf` and `nb` match your training configuration (default: nf=48, nb=11)
        - The model expects single-channel grayscale images
        
        **For Best Quality:**
        - Use images similar to the training data distribution
        - If you have OOM issues, reduce 'Max Image Dimension'
        - Upload ground truth images to see full evaluation metrics
        
        **Interpreting Results:**
        - PSNR >30 dB is generally considered very good
        - SSIM >0.95 indicates excellent structural preservation
        - Higher entropy means more detail is preserved
        - Edge strength indicates sharpness
        """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "ESRGAN Ultrasound Denoising | Built with Streamlit & PyTorch"
    "</div>",
    unsafe_allow_html=True
)
