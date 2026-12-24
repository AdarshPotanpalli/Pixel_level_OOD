import math
import os
from functools import partial
from pathlib import Path
import time
from typing import Optional
import torch as t
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.distributions import Normal
from torch.optim.lr_scheduler import LambdaLR  # pytorch's learning rate scheduler to schedule the lr using a user defined function
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.io import read_image  # reads and converts image to tensor
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve
from PIL import Image


def evaluate_dataset(bpd_maps, mask_paths, non_ood = [255,255,255], ood = [255,102,0]):
  """Computes global AUPR and FPR@95TPR using the 2D BPD maps (H, W)

  and RGB masks where:
    - (0, 0, 0)       = Ignore / Void
    - (255, 255, 255) = Non-OOD (0)
    - (255, 102, 0)   = OOD (1)
  """
  all_scores = []
  all_labels = []

  for bpd_map, mask_path in zip(bpd_maps, mask_paths):
    # Ensure 2D numpy array of shape (720, 1280)
    if hasattr(bpd_map, "detach"):
      bpd_map = bpd_map.detach().cpu().numpy()
    bpd_map = np.asarray(bpd_map)

    # Load RGB mask: shape (720, 1280, 3)
    rgb = np.array(Image.open(mask_path).convert("RGB"))

    # Match exact RGB colors
    is_non_ood = (
        (rgb[:, :, 0] == non_ood[0]) & (rgb[:, :, 1] == non_ood[1]) & (rgb[:, :, 2] == non_ood[2])
    )
    is_ood = (rgb[:, :, 0] == ood[0]) & (rgb[:, :, 1] == ood[1]) & (rgb[:, :, 2] == ood[2])

    # Exclude (0, 0, 0) black ignore pixels
    valid_mask = is_non_ood | is_ood
    labels = is_ood.astype(np.int32)

    # Index 2D map directly with 2D boolean mask (returns 1D array of valid pixels)
    all_scores.append(bpd_map[valid_mask])
    all_labels.append(labels[valid_mask])

  scores_flat = np.concatenate(all_scores)
  labels_flat = np.concatenate(all_labels)

  # Compute AUPR and FPR@95TPR
  aupr = average_precision_score(labels_flat, scores_flat) * 100.0
  fpr, tpr, thresholds = roc_curve(labels_flat, scores_flat, pos_label=1)
  idx_95 = np.where(tpr >= 0.95)[0][0]

  return {
      "AUPR (%)": round(aupr, 2),
      "FPR@95TPR (%)": round(fpr[idx_95] * 100.0, 2),
      "Threshold@95TPR": float(thresholds[idx_95]),
  }


def _cosine_schedule(  # does both warmup and lr decay
    current_step,
    *,
    num_warmup_steps,
    num_training_steps,
    min_lr_scale,
    num_cycles,
):
    if current_step < num_warmup_steps:  # return warmup multiplier, if less than number of warmup steps
        return float(current_step) / float(max(1, num_warmup_steps))

    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(
        min_lr_scale,
        min_lr_scale + 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * (2.0) * progress)) * (1.0 - min_lr_scale),
    )


def cosine_schedule(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    min_lr_scale=0.1,
    num_cycles=0.5,
    last_epoch=-1,
):
    lr_lambda = partial(  # creates a new function where the schedule config is fixed
        _cosine_schedule,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_scale=min_lr_scale,
        num_cycles=num_cycles,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def bits_per_dim(logits, logdet, dim_count, pdf=None):  # logits is the transformed latent representation z
    if pdf is None:
        pdf = Normal(0.0, 1.0)

    nll = -pdf.log_prob(logits)  # (- log(pz(z))) # where each latent value will get its own nll (z of dim B X H X W X C)
    nll = t.sum(
        nll,
        dim=tuple(range(1, nll.dim()))  # so t.sum sums the values for all dimension except the batch dimension
    )
    nll = nll.unsqueeze(-1)  # adds a dimension, so if its (64,) -> (64,1)

    bits = nll - logdet  # so bits is basically nll optimisation equation on the left side (nll of image/ high dim feature grid)
    normalizer = t.log(t.tensor(2, device=nll.device)) * dim_count  # Dlog(2) is normaliser

    return (
        bits.mean() / normalizer,
        nll.mean() / normalizer,
        logdet.mean() / normalizer
    )


# bits_per_dim per patch sample
def bits_per_dim_per_patch(logits, logdet, dim_count, pdf=None):
    if pdf is None:
        pdf = Normal(0.0, 1.0)

    nll = -pdf.log_prob(logits)
    nll = t.sum(nll, dim=tuple(range(1, nll.dim())))  # (B,)
    logdet = logdet.reshape(-1)  # safe even if B == 1

    bits = nll - logdet
    normalizer = t.log(t.tensor(2.0, device=nll.device)) * dim_count

    bpd = bits / normalizer
    nll_val = nll / normalizer
    logdet_val = logdet / normalizer

    return bpd, nll_val, logdet_val

def class_conditional_prior_bpd_and_contrast(
    logits,
    logdet,
    y_true,
    dim_count,
    prior_means,
    prior_log_stds,
    lambda_contrast=0.1,
    tau=0.05,
):
    """Evaluates single-pass z (B, P, D) against all C learned class Gaussians N(mu_c, sigma_c^2).
    Zero extra transformer forward passes: computes both exact class-conditional BPD
    and cross-class contrastive loss directly in latent space.
    """
    B = logits.shape[0]
    normalizer = t.log(t.tensor(2.0, device=logits.device)) * dim_count

    # logits: (B, P, D) -> (B, 1, P, D); priors: (1, C, P, D)
    stds = t.exp(prior_log_stds.clamp(-5.0, 3.0))
    prior_pdf = Normal(prior_means.unsqueeze(0), stds.unsqueeze(0))

    # Per-class latent NLL in bits/dim: shape (B, C)
    nll_all = -prior_pdf.log_prob(logits.unsqueeze(1)).sum(dim=(2, 3)) / normalizer

    batch_idx = t.arange(B, device=logits.device)
    nll_true = nll_all[batch_idx, y_true]
    logdet_val = logdet.reshape(-1) / normalizer
    bpd_true = nll_true - logdet_val

    # Contrastive cross-entropy in latent space: pull z toward N(mu_y, sigma_y^2), push away from c != y
    contrast_loss = F.cross_entropy(-nll_all / tau, y_true)
    total_loss = bpd_true.mean() + lambda_contrast * contrast_loss

    return total_loss, bpd_true.mean(), nll_true.mean(), logdet_val.mean(), contrast_loss   

# ================ Dataset for full feature maps =========================

class RawFeatureDataset(Dataset):
    def __init__(
        self,
        feature_dir,
        label_dir: Optional[str] = None,
        is_train: bool = True,
        noise_scale: float = 0.015,
        channel_drop: float = 0.05,
    ):
        self.feature_dir = Path(feature_dir)
        self.feature_paths = sorted(self.feature_dir.rglob("*.pt"))
        if not self.feature_paths:
            raise RuntimeError(f"No feature map files found in {feature_dir}")

        self.label_dir = Path(label_dir) if label_dir is not None else None
        self.is_train = is_train
        self.noise_scale = noise_scale
        self.channel_drop = channel_drop

    def __len__(self):
        return len(self.feature_paths)

    def __getitem__(self, index):
        feature_path = self.feature_paths[index]
        data = t.load(feature_path, map_location="cpu")

        labels = None
        if isinstance(data, dict):
            features = data["features"]
            if "labels" in data:
                labels = data["labels"]
        else:
            features = data

        # Load external (H/16, W/16) PNG label mask directly from {label_dir}/{city}/{base_stem}_gtFine_labelTrainIds.png
        if self.label_dir is not None and labels is None:
            city_name = feature_path.parent.name
            base_stem = feature_path.stem.replace("_leftImg8bit", "")
            label_path = self.label_dir / city_name / f"{base_stem}_gtFine_labelTrainIds.png"
            mask_np = np.array(Image.open(label_path), dtype=np.uint8)
            labels = t.from_numpy(mask_np)

        # Shape: (H, W, C) -> e.g., (64, 128, 384)
        features = features.float()
        if labels is not None:
            labels = labels.long()  # Shape: (H, W) -> e.g., (64, 128) with values in {0..18, 255}

        if self.is_train:
            # 1. Random Horizontal Flip (along W dimension = dim 1) applied identically to features and labels
            if t.rand(1).item() < 0.5:
                features = t.flip(features, dims=[1])
                if labels is not None:
                    labels = t.flip(labels, dims=[1])

            # 2. Structured Channel Dropout (permute to (1, C, H, W) for dropout2d)
            if self.channel_drop > 0.0:
                features = (
                    F.dropout2d(features.permute(2, 0, 1).unsqueeze(0), p=self.channel_drop, training=True)
                    .squeeze(0)
                    .permute(1, 2, 0)
                )

            # 3. Gaussian Jitter (continuous dequantization)
            if self.noise_scale > 0.0:
                noise_std = self.noise_scale * features.std()
                features = features + t.randn_like(features) * noise_std

        if labels is not None:
            return features, labels
        return features
    

# ===================== Image-Level Dataset (On-the-Fly DINOv3 Extraction) ==============

class ImageDataset(Dataset):
    """Loads raw RGB images (and optional semantic label masks) for real-time

    DINOv3 feature extraction with minimal image-level augmentations:
    random crop, random horizontal flip, and brightness/contrast jitter.
    """

    def __init__(
        self,
        image_dir,
        label_dir: Optional[str] = None,
        is_train: bool = True,
        extensions=(".png", ".jpg", ".jpeg", ".webp"),
        crop_size: Optional[tuple] = (512,1028),  # (H, W), must be divisible by 16
        brightness: float = 0.2, # +- 20%
        contrast: float = 0.2, # +- 20%
    ):
        self.image_dir = Path(image_dir)
        self.image_paths = sorted(
            p for p in self.image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        )
        if not self.image_paths:
            raise RuntimeError(f"No image files found in {image_dir}")

        self.label_dir = Path(label_dir) if label_dir is not None else None
        self.is_train = is_train
        self.crop_size = crop_size

        photometric_ops = []
        if self.is_train and (brightness > 0.0 or contrast > 0.0):
            photometric_ops.append(
                transforms.ColorJitter(brightness=brightness, contrast=contrast)
            )

        self.image_transform = transforms.Compose(
            photometric_ops
            + [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")

        labels = None
        if self.label_dir is not None:
            city_name = image_path.parent.name
            base_stem = image_path.stem.replace("_leftImg8bit", "")
            label_path = self.label_dir / city_name / f"{base_stem}_gtFine_labelTrainIds.png"
            mask_np = np.array(Image.open(label_path), dtype=np.uint8)
            labels = t.from_numpy(mask_np).long()

        if self.is_train:
            # 1. Joint Random Crop (aligned to 16px DINOv3 patch grid)
            if self.crop_size is not None:
                i, j, h, w = transforms.RandomCrop.get_params(image, output_size=self.crop_size)
                i = (i // 16) * 16
                j = (j // 16) * 16
                image = transforms.functional.crop(image, i, j, h, w)

                if labels is not None:
                    # Handle either full-res (H, W) masks or downsampled (H/16, W/16) masks
                    if labels.shape[0] == image.height and labels.shape[1] == image.width:
                        labels = labels[i : i + h, j : j + w]
                    else:
                        li, lj, lh, lw = i // 16, j // 16, h // 16, w // 16
                        labels = labels[li : li + lh, lj : lj + lw]

            # 2. Joint Random Horizontal Flip
            if t.rand(1).item() < 0.5:
                image = transforms.functional.hflip(image)
                if labels is not None:
                    labels = t.flip(labels, dims=[1])

        image_tensor = self.image_transform(image)  # Shape: (3, H, W)

        if labels is not None:
            return image_tensor, labels
        return image_tensor