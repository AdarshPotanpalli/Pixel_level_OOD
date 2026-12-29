import math
import os
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModel
from src import Jet, ClassMixtureJet
from src.util import bits_per_dim_per_patch
from torch.distributions import Normal

CONVNEXT_SIZE_REDUCTION_FACTORS = {1: 4, 2: 8, 3: 16, 4: 32}

def _score_patch_batch(jet_model, x_batch: torch.Tensor, patch_dim_count: int):
    """Scores a batch of (B, 3, 3, C) patches using either unconditioned JeT

    or class-conditional ClassMixtureJet / JeT marginalized via logsumexp.
    """
    is_conditional = bool(getattr(jet_model, "class_conditional", False))

    if not is_conditional:
        logits, logdet = jet_model(x_batch)
        bpd, nll, logdet_metric = bits_per_dim_per_patch(logits, logdet, patch_dim_count)
        return (
            bpd.reshape(-1),
            nll.reshape(-1),
            logits,
            logdet_metric.reshape(-1),
        )

    num_classes = int(getattr(jet_model, "num_classes", 7))
    B_curr, H_p, W_p, C_dim = x_batch.shape
    device = x_batch.device

    # Repeat each patch across all `num_classes` -> (B * num_classes, 3, 3, C)
    x_rep = (
        x_batch.unsqueeze(1)
        .expand(-1, num_classes, -1, -1, -1)
        .reshape(-1, H_p, W_p, C_dim)
    )
    y_rep = (
        torch.arange(num_classes, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(B_curr, -1)
        .reshape(-1)
    )

    logits_rep, logdet_rep = jet_model(x_rep, y=y_rep)

    prior_means = getattr(jet_model, "prior_means", None)
    prior_log_stds = getattr(jet_model, "prior_log_stds", None)
    if prior_means is not None and prior_log_stds is not None:
        prior_pdf = Normal(
            prior_means[y_rep],
            torch.exp(prior_log_stds[y_rep].clamp(-5.0, 3.0)),
        )
    else:
        prior_pdf = None

    bpd_all, nll_all, logdet_all = bits_per_dim_per_patch(
        logits_rep, logdet_rep, patch_dim_count, pdf=prior_pdf
    )

    bpd_all = bpd_all.view(B_curr, num_classes)
    nll_all = nll_all.view(B_curr, num_classes)
    logdet_all = logdet_all.view(B_curr, num_classes)
    logits_all = logits_rep.view(B_curr, num_classes, H_p, W_p, C_dim)

    # Exact mixture marginal BPD: -log_2( (1/C) * sum_c p(x | y=c) ) / D
    scale = patch_dim_count * math.log(2.0)
    bpd_marginal = -torch.logsumexp(
        -bpd_all * scale - math.log(num_classes), dim=1
    ) / scale

    # Gather best-matching class statistics to preserve exact return tensor shapes
    best_cls = bpd_all.argmin(dim=1)
    batch_idx = torch.arange(B_curr, device=device)
    best_logits = logits_all[batch_idx, best_cls]
    best_nll = nll_all[batch_idx, best_cls]
    best_logdet = logdet_all[batch_idx, best_cls]

    return bpd_marginal, best_nll, best_logits, best_logdet


def run_patch_inference(
    image_path: str,
    jet_model_path: str,
    jet_config: dict = {},
    weighted_attention: bool = False,
    dinov3_model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
    patch_batch_size: int = 256,
    hf_token: str = None,
    image_interpolate_factor=2,
    feature_map_interpolate_factor=2,
    convnext_stage: int = None,
):
    """
    Runs dynamic pipeline inference on a single image without resizing:
    1. Extracts DINOv3 spatial features at native resolution.
    2. Dynamically calculates spatial grids to prevent distortion.
    3. Slices features into overlapping 3x3 patch grids.
    4. Runs inference through JeT (unconditioned or class-conditional mixture) in batches.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ==========================================
    # 1. Load Pretrained Models
    # ==========================================
    print(f"[INFO] Loading DINOv3 backbone: {dinov3_model_name}...")
    dino_model = AutoModel.from_pretrained(dinov3_model_name, token=hf_token).to(device)
    dino_model.eval()

    print("[INFO] Loading trained JeT model...")
    checkpoint = torch.load(jet_model_path, map_location=device)
    resolved_config = dict(checkpoint.get("jet_config", jet_config) or jet_config)
    if "weighted_attention" not in resolved_config:
        resolved_config["weighted_attention"] = bool(weighted_attention)
    else:
        resolved_config["weighted_attention"] = bool(resolved_config["weighted_attention"])

    is_mixture = bool(
        checkpoint.get("is_mixture", resolved_config.get("is_mixture", False))
    )
    is_class_conditional = bool(
        checkpoint.get("class_conditional", resolved_config.get("class_conditional", False))
    ) or is_mixture

    if is_mixture:
        orig_jet_model = ClassMixtureJet(**resolved_config).to(device)
        arch_name = "ClassMixtureJet"
    else:
        resolved_config = dict(resolved_config, class_conditional=is_class_conditional)
        orig_jet_model = Jet(**resolved_config).to(device)
        arch_name = "Class-Conditional JeT" if is_class_conditional else "Unconditioned JeT"

    orig_jet_model.load_state_dict(checkpoint["model"])
    orig_jet_model.eval()

    print(
        f"[INFO] Architecture: {arch_name} | class_conditional={orig_jet_model.class_conditional}"
        f" (num_classes={orig_jet_model.num_classes}) | weighted_attention={resolved_config['weighted_attention']}"
    )

    # Freeze weights
    for p in dino_model.parameters():
        p.requires_grad = False
    for p in orig_jet_model.parameters():
        p.requires_grad = False

    # ==========================================
    # 2. Preprocess Single Image (No Resize)
    # ==========================================
    image_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    print(f"[INFO] Loading image from {image_path}")
    image = Image.open(image_path).convert("RGB")

    orig_w, orig_h = image.size
    img_tensor = image_transform(image).unsqueeze(0).to(device)

    img_tensor = F.interpolate(
        img_tensor, scale_factor=image_interpolate_factor, mode="bilinear", align_corners=False
    )
    _, _, scaled_h, scaled_w = img_tensor.shape

    # ==========================================
    # 3. Dynamic DINOv3 Feature Extraction
    # ==========================================
    is_convnext = "convnext" in dinov3_model_name.lower() and convnext_stage is not None
    size_reduction_factor = CONVNEXT_SIZE_REDUCTION_FACTORS[convnext_stage] if is_convnext else 16
    h_patches = scaled_h // size_reduction_factor
    w_patches = scaled_w // size_reduction_factor

    print(f"[INFO] Image shape: ({orig_h}x{orig_w}). Expected feature grid: ({h_patches}x{w_patches})")
    print("[INFO] Extracting DINOv3 feature map...")
    with torch.no_grad():
        if is_convnext:
            outputs = dino_model(img_tensor, output_hidden_states=True)
            spatial_features = (
                outputs.hidden_states[convnext_stage]
                .permute(0, 2, 3, 1)
                .contiguous()
            )
            D = spatial_features.shape[-1]
        else:
            outputs = dino_model(img_tensor)

            num_prefix_tokens = 1 + dino_model.config.num_register_tokens
            patch_tokens = outputs.last_hidden_state[:, num_prefix_tokens:]

            B, N, D = patch_tokens.shape
            assert N == h_patches * w_patches, f"Expected {h_patches*w_patches} patch tokens, got {N}."
            spatial_features = patch_tokens.reshape(B, h_patches, w_patches, D)

    # ==========================================
    # 4. Extract Overlapping 3x3 Patch Grids
    # ==========================================
    print("[INFO] Extracting overlapping 3x3 grids from feature map...")
    x_perm = spatial_features.permute(0, 3, 1, 2)
    x_perm = F.interpolate(
        x_perm, scale_factor=feature_map_interpolate_factor, mode="bilinear", align_corners=False
    )
    _, _, up_h, up_w = x_perm.shape

    patches = F.unfold(x_perm, kernel_size=3, stride=1)
    patches = patches.transpose(1, 2).reshape(-1, D, 3, 3).permute(0, 2, 3, 1).contiguous()
    print(f"[INFO] Total generated 3x3 patch grids to process: {patches.shape}")

    # ==========================================
    # 5. Inference Batches Through JeT Model
    # ==========================================
    print(f"[INFO] Streaming patches through JeT model (Batch Size: {patch_batch_size})...")

    C_dim = patches.shape[-1]
    patch_dim_count = 3 * 3 * C_dim

    print(f"[INFO] Patch Dimension Count for BPD calculation: {patch_dim_count}")

    all_logits = []
    all_logdets = []
    all_bpds = []
    all_nlls = []

    with torch.no_grad():
        for i in range(0, patches.shape[0], patch_batch_size):
            x_batch = patches[i : i + patch_batch_size].to(device)

            bpd, nll, logits, logdet_metric = _score_patch_batch(
                orig_jet_model, x_batch, patch_dim_count
            )

            all_logits.append(logits.cpu())
            all_logdets.append(logdet_metric.cpu())
            all_bpds.append(bpd.cpu())
            all_nlls.append(nll.cpu())

    final_logits = torch.cat(all_logits, dim=0)
    final_logdets = torch.cat(all_logdets, dim=0)
    final_bpds = torch.cat(all_bpds, dim=0)
    final_nlls = torch.cat(all_nlls, dim=0)
    out_h = up_h - 3 + 1
    out_w = up_w - 3 + 1

    mean_image_bpd = final_bpds.mean().item()

    print("[SUCCESS] Inference complete!")
    print(f"-> Average Image Score (BPD): {mean_image_bpd:.4f}")
    print(f"-> Logits Shape: {final_logits.shape}")
    print(f"-> BPD Array Shape: {final_bpds.shape}")

    return final_bpds, final_nlls, final_logits, final_logdets, (out_h, out_w)


def run_patch_inference_without_logs(
    dino_model,
    orig_jet_model,
    image_path: str,
    patch_batch_size: int = 256,
    image_interpolate_factor=2,
    feature_map_interpolate_factor=2,
    convnext_stage: int = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 1. Load Pretrained Models
    # ==========================================
    dino_model = dino_model.to(device)
    dino_model.eval()
    orig_jet_model = orig_jet_model.to(device)
    orig_jet_model.eval()

    # ==========================================
    # 2. Preprocess Single Image (No Resize)
    # ==========================================
    image_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    image = Image.open(image_path).convert("RGB")

    orig_w, orig_h = image.size
    img_tensor = image_transform(image).unsqueeze(0).to(device)

    img_tensor = F.interpolate(
        img_tensor, scale_factor=image_interpolate_factor, mode="bilinear", align_corners=False
    )
    _, _, scaled_h, scaled_w = img_tensor.shape

    # ==========================================
    # 3. Dynamic DINOv3 Feature Extraction
    # ==========================================
    is_convnext = convnext_stage is not None
    size_reduction_factor = CONVNEXT_SIZE_REDUCTION_FACTORS[convnext_stage] if is_convnext else 16
    h_patches = scaled_h // size_reduction_factor
    w_patches = scaled_w // size_reduction_factor

    with torch.no_grad():
        if is_convnext:
            outputs = dino_model(img_tensor, output_hidden_states=True)
            spatial_features = (
                outputs.hidden_states[convnext_stage]
                .permute(0, 2, 3, 1)
                .contiguous()
            )
            D = spatial_features.shape[-1]
        else:
            outputs = dino_model(img_tensor)

            num_prefix_tokens = 1 + dino_model.config.num_register_tokens
            patch_tokens = outputs.last_hidden_state[:, num_prefix_tokens:]

            B, N, D = patch_tokens.shape
            assert N == h_patches * w_patches, f"Expected {h_patches*w_patches} patch tokens, got {N}."
            spatial_features = patch_tokens.reshape(B, h_patches, w_patches, D)

    # ==========================================
    # 4. Extract Overlapping 3x3 Patch Grids
    # ==========================================
    x_perm = spatial_features.permute(0, 3, 1, 2)
    x_perm = F.interpolate(
        x_perm, scale_factor=feature_map_interpolate_factor, mode="bilinear", align_corners=False
    )
    _, _, up_h, up_w = x_perm.shape

    patches = F.unfold(x_perm, kernel_size=3, stride=1)
    patches = patches.transpose(1, 2).reshape(-1, D, 3, 3).permute(0, 2, 3, 1).contiguous()

    # ==========================================
    # 5. Inference Batches Through JeT Model
    # ==========================================
    C_dim = patches.shape[-1]
    patch_dim_count = 3 * 3 * C_dim

    all_logits = []
    all_logdets = []
    all_bpds = []
    all_nlls = []

    with torch.no_grad():
        for i in range(0, patches.shape[0], patch_batch_size):
            x_batch = patches[i : i + patch_batch_size].to(device)

            bpd, nll, logits, logdet_metric = _score_patch_batch(
                orig_jet_model, x_batch, patch_dim_count
            )

            all_logits.append(logits.cpu())
            all_logdets.append(logdet_metric.cpu())
            all_bpds.append(bpd.cpu())
            all_nlls.append(nll.cpu())

    final_logits = torch.cat(all_logits, dim=0)
    final_logdets = torch.cat(all_logdets, dim=0)
    final_bpds = torch.cat(all_bpds, dim=0)
    final_nlls = torch.cat(all_nlls, dim=0)
    out_h = up_h - 3 + 1
    out_w = up_w - 3 + 1

    return final_bpds, final_nlls, final_logits, final_logdets, (out_h, out_w)
