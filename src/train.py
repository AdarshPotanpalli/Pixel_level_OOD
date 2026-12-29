import os
import json
import math
import fire
import numpy as np
import torch as t
from torch.distributions import Normal
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm import tqdm
import time
import torch.nn.functional as F
from src import Jet, ClassMixtureJet
from src.util import bits_per_dim, bits_per_dim_per_patch
from src.util import cosine_schedule
from src.util import RawFeatureDataset, ImageDataset
from transformers import AutoModel
from dotenv import load_dotenv
from pathlib import Path
from PIL import Image
from src.inference import run_patch_inference_without_logs
from src.util import evaluate_dataset, class_conditional_prior_bpd_and_contrast

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

CONVNEXT_SIZE_REDUCTION_FACTORS = {1: 4, 2: 8, 3: 16, 4: 32}

def train(
    jet_config={},  # supports unconditioned Jet, class-conditional Jet, and ClassMixtureJet (is_mixture=True)
    weighted_attention: bool = False,
    image_batch_size=4,
    batch_size=64,
    accumulate_steps=16,  # number of mini batches accumulated before optimizer update, effective batch size = 64x16
    epochs=50,
    warmup_percentage=0.1,  # percentage of training steps for learning rate warmup
    max_grad_norm=1.0,  # max grad allowed before clipping
    learning_rate=5e-5,
    weight_decay=1e-4,  # AdamW weight decay
    adam_betas=(0.9, 0.95),  # coefficients of AdamW
    features_path_train="/mnt/wsl/l/train_features",  # feature maps train path
    use_image_dataset: bool = False,
    image_path_train: str = "dataset/cityscapes/leftImg8bit/train",
    labels_path_train="/mnt/wsl/l/train_labels",  # labels path in cityscapes trainIds/metaclasses (0..C-1, 255), H/16 W/16
    num_workers=2,
    patch_stride=3,
    device="cuda",
    checkpoint_path="jet_dino.pt",
    best_checkpoint_path="best_jet_dino.pt",
    log_dir="logs",
    patience=5,
    min_delta=0.05,
    metrics="metrics",
    dinov3_model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
    convnext_stage: int = None,
    val_dir: str = Path("dataset/dataset_AnomalyTrack"),
    image_interpolate_factor=1,
    feature_map_interpolate_factor=1,
    anomaly_scores_interpolate_factor=16,
    ignore_index=255,
    lambda_contrast: float = 0.1,
    contrast_tau: float = 0.05,
):
    t.set_float32_matmul_precision("medium")
    val_dir = Path(val_dir)
    resolved_jet_config = dict(jet_config)
    if "weighted_attention" not in resolved_jet_config:
        resolved_jet_config["weighted_attention"] = bool(weighted_attention)
    else:
        resolved_jet_config["weighted_attention"] = bool(resolved_jet_config["weighted_attention"])

    is_mixture = bool(resolved_jet_config.get("is_mixture", False))
    class_conditional = bool(resolved_jet_config.get("class_conditional", False)) or is_mixture

    is_convnext = "convnext" in dinov3_model_name.lower()
    if is_convnext:
        size_reduction_factor = CONVNEXT_SIZE_REDUCTION_FACTORS[convnext_stage]
    else:
        convnext_stage = None
        size_reduction_factor = 16

    # Setup logging directory and file paths
    os.makedirs(log_dir, exist_ok=True)
    csv_log_path = os.path.join(log_dir, f"{metrics}.csv")
    json_log_path = os.path.join(log_dir, f"{metrics}.json")

    if not os.path.exists(csv_log_path):
        with open(csv_log_path, "w") as f:
            f.write(
                "epoch,train_bpd,train_nll,train_logdet,train_contrast,val_aupr,val_fpr95tpr,lr\n"
            )

    metrics_history = []
    best_val_aupr = 0
    patience_counter = 0

    # loading the Dino V3 model and putting it on eval mode
    print(f"[INFO] Loading DINOv3 backbone: {dinov3_model_name}")
    dino_model = AutoModel.from_pretrained(dinov3_model_name, token=hf_token).to(device)
    dino_model.eval()
    for p in dino_model.parameters():
        p.requires_grad = False

    print("[INFO] Creating train and val dataset")
    if use_image_dataset:
        print(f"[INFO] Using ImageDataset from: {image_path_train}")
        dataset = ImageDataset(
            image_dir=image_path_train,
            label_dir=labels_path_train if class_conditional else None,
            is_train=True,
        )
    else:
        print(f"[INFO] Using RawFeatureDataset from: {features_path_train}")
        dataset = RawFeatureDataset(
            features_path_train,
            label_dir=labels_path_train if class_conditional else None,
        )

    # Get configuration from a sample
    first_item = dataset[0]
    if isinstance(first_item, (tuple, list)):
        raw_sample = first_item[0]
    else:
        if class_conditional:
            raise ValueError(
                "class_conditional=True / is_mixture=True requires the dataset to return (data, label_map)."
            )
        raw_sample = first_item

    if use_image_dataset:
        # raw_sample is (3, H, W) -> DINOv3 feature map will be (H/size_reduction_factor, W/size_reduction_factor, D)
        img_h, img_w = raw_sample.shape[-2], raw_sample.shape[-1]
        channels = int(resolved_jet_config["patch_dim"])
        sample_shape = (img_h // size_reduction_factor, img_w // size_reduction_factor, channels)
    else:
        sample_shape = raw_sample.shape  # e.g., (64, 128, 384) -> (H, W, C)
        channels = sample_shape[-1]

    patch_dim_count = 3 * 3 * channels

    print("[INFO] Creating train and val dataloader")
    dataloader = DataLoader(
        dataset,
        batch_size=image_batch_size,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=t.cuda.is_available(),
        shuffle=True,
    )

    # Gather validation paths once before the epoch loop
    val_images_dir = val_dir / "images"
    val_masks_dir = val_dir / "labels_masks"
    val_images = sorted(str(p) for p in val_images_dir.glob("validation*.jpg"))
    val_masks = sorted(str(p) for p in val_masks_dir.glob("*_labels_semantic_color.png"))

    if is_mixture:
        num_classes = int(resolved_jet_config.get("num_classes", 7))
        print(f"[INFO] Creating ClassMixtureJet model ({num_classes} independent class flows)")
        orig_model = ClassMixtureJet(**resolved_jet_config).to(device)
    elif class_conditional:
        num_classes = int(resolved_jet_config.get("num_classes", 19))
        print(
            f"[INFO] Creating class-conditional JeT model ({num_classes} classes, "
            f"GMM prior + contrastive loss lambda={lambda_contrast}, tau={contrast_tau})"
        )
        orig_model = Jet(**resolved_jet_config).to(device)
    else:
        print("[INFO] Creating unconditioned JeT model")
        orig_model = Jet(**resolved_jet_config).to(device)

    print(f"# Params: {sum(p.numel() for p in orig_model.parameters() if p.requires_grad):,}")

    if device == "cpu":
        model = orig_model
    elif is_mixture:
        # dynamic=True avoids recompilation as per-class patch bucket sizes vary across batches
        model = t.compile(orig_model, dynamic=True)
    else:
        model = t.compile(orig_model)

    print("[INFO] Configuring optimizer and lr scheduler")
    opt = t.optim.AdamW(
        model.parameters(), betas=adam_betas, weight_decay=weight_decay, lr=learning_rate
    )

    h, w, c = sample_shape
    patches_per_image = ((h - 3) // patch_stride + 1) * ((w - 3) // patch_stride + 1)
    batches_per_step = int(np.ceil((patches_per_image * image_batch_size) / batch_size))

    total_steps = ((len(dataloader) * batches_per_step) // accumulate_steps) * epochs
    warmup_steps = int(total_steps * warmup_percentage)

    scheduler = cosine_schedule(
        opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps, min_lr_scale=0.01
    )

    num_prefix_tokens = 1 + getattr(dino_model.config, "num_register_tokens", 0)

    print("[INFO] Starting training loop")
    gn = 0.0

    for epoch in range(epochs):
        pbar = tqdm(total=total_steps // epochs, desc=f"Epoch {epoch+1}/{epochs}")

        steps = 0
        log_bpd, log_nll, log_logdet, log_contrast = 0.0, 0.0, 0.0, 0.0

        epoch_train_bpd, epoch_train_nll, epoch_train_logdet, epoch_train_contrast = (
            0.0, 0.0, 0.0, 0.0
        )
        total_train_updates = 0

        for batch in dataloader:
            if class_conditional:
                data, label_map = batch
                data = data.to(device, non_blocking=True)
                label_map = label_map.to(device, non_blocking=True)
            else:
                data = batch[0] if isinstance(batch, (tuple, list)) else batch
                data = data.to(device, non_blocking=True)
                label_map = None

            if use_image_dataset:
                with t.no_grad(), t.amp.autocast("cuda", dtype=t.float16, enabled=(device != "cpu")):
                    if is_convnext:
                        outputs = dino_model(data, output_hidden_states=True)
                        image_feature_map = (
                            outputs.hidden_states[convnext_stage]
                            .permute(0, 2, 3, 1)
                            .contiguous()
                            .float()
                        )
                    else:
                        outputs = dino_model(data)
                        patch_tokens = outputs.last_hidden_state[:, num_prefix_tokens:]
                        B_img, _, D_feat = patch_tokens.shape
                        h_p, w_p = data.shape[-2] // 16, data.shape[-1] // 16
                        image_feature_map = patch_tokens.reshape(B_img, h_p, w_p, D_feat).float()

                    # Exact same feature-space augmentations as RawFeatureDataset
                    noise_scale = 0.015
                    channel_drop = 0.05
                    if channel_drop > 0.0:
                        image_feature_map = F.dropout2d(
                            image_feature_map.permute(0, 3, 1, 2),
                            p=channel_drop,
                            training=True,
                        ).permute(0, 2, 3, 1)

                    if noise_scale > 0.0:
                        noise_std = noise_scale * image_feature_map.std(dim=(1, 2, 3), keepdim=True)
                        image_feature_map = image_feature_map + t.randn_like(image_feature_map) * noise_std
            else:
                image_feature_map = data

            if patch_stride > 1:
                dy = t.randint(0, patch_stride, (1,)).item()
                dx = t.randint(0, patch_stride, (1,)).item()
                image_feature_map = image_feature_map[:, dy:, dx:, :]
                if label_map is not None:
                    label_map = label_map[:, dy:, dx:]

            b, h, w, c = image_feature_map.shape

            x_perm = image_feature_map.permute(0, 3, 1, 2)
            patches = F.unfold(x_perm, kernel_size=3, stride=patch_stride)
            patches = (
                patches.transpose(1, 2)
                .reshape(-1, c, 3, 3)
                .permute(0, 2, 3, 1)
                .contiguous()
            )

            if class_conditional:
                # Extract center 16x16 token class ID (1, 1) of each 3x3 patch
                y_unfold = F.unfold(
                    label_map.unsqueeze(1).float(), kernel_size=3, stride=patch_stride
                )
                patch_labels = (
                    y_unfold.transpose(1, 2).reshape(-1, 1, 3, 3)[:, 0, 1, 1].long()
                )

                # Keep only patches whose center token met the >=90% purity threshold
                valid_mask = patch_labels != ignore_index
                patches = patches[valid_mask]
                patch_labels = patch_labels[valid_mask]
            else:
                patch_labels = None

            total_image_patches = patches.shape[0]
            if total_image_patches == 0:
                continue

            for i in range(0, total_image_patches, batch_size):
                x = patches[i : i + batch_size]
                y = patch_labels[i : i + batch_size] if class_conditional else None

                # Single 1x forward pass (identical speed & VRAM to unconditioned Jet)
                logits, logdet = model(x, y=y)

                if class_conditional and not is_mixture:
                    loss, bpd, nll, logdet, contrast_loss = (
                        class_conditional_prior_bpd_and_contrast(
                            logits,
                            logdet,
                            y,
                            patch_dim_count,
                            orig_model.prior_means,
                            orig_model.prior_log_stds,
                            lambda_contrast=lambda_contrast,
                            tau=contrast_tau,
                        )
                    )
                else:
                    bpd, nll, logdet = bits_per_dim(logits, logdet, patch_dim_count)
                    contrast_loss = t.zeros_like(bpd)
                    loss = bpd

                (loss / accumulate_steps).backward()

                log_bpd += bpd.detach().cpu().item() / accumulate_steps
                log_nll += nll.detach().cpu().item() / accumulate_steps
                log_logdet += logdet.detach().cpu().item() / accumulate_steps
                log_contrast += contrast_loss.detach().cpu().item() / accumulate_steps

                steps += 1
                if steps % accumulate_steps == 0:
                    gn = clip_grad_norm_(model.parameters(), max_grad_norm).cpu().item()
                    opt.step()
                    scheduler.step()
                    opt.zero_grad()

                    epoch_train_bpd += log_bpd
                    epoch_train_nll += log_nll
                    epoch_train_logdet += log_logdet
                    epoch_train_contrast += log_contrast
                    total_train_updates += 1

                    pbar.update(1)
                    lr = scheduler.get_last_lr()[0]
                    pbar.set_postfix(
                        dict(
                            bpd=log_bpd,
                            nll=log_nll,
                            logdet=log_logdet,
                            cl=log_contrast,
                            gn=gn,
                            lr=lr,
                        )
                    )

                    log_bpd, log_nll, log_logdet, log_contrast = 0.0, 0.0, 0.0, 0.0

        train_bpd = epoch_train_bpd / max(1, total_train_updates)
        train_nll = epoch_train_nll / max(1, total_train_updates)
        train_logdet = epoch_train_logdet / max(1, total_train_updates)
        train_contrast = epoch_train_contrast / max(1, total_train_updates)

        pbar.close()

        orig_model.eval()
        t.save(
            dict(
                model=orig_model.state_dict(),
                opt=opt.state_dict(),
                epoch=epoch,
                jet_config=resolved_jet_config,
                class_conditional=class_conditional,
                is_mixture=is_mixture,
                dinov3_model_name=dinov3_model_name,
                is_convnext= is_convnext,
                convnext_stage=convnext_stage,
            ),
            checkpoint_path,
        )

        # ===================== Validation Loop ===========================
        bpd_maps = []
        for img_path in tqdm(val_images, desc="validation"):
            val_bpds, _, _, _, out_shape = run_patch_inference_without_logs(
                dino_model=dino_model,
                orig_jet_model=orig_model,
                image_path=img_path,
                image_interpolate_factor=image_interpolate_factor,
                feature_map_interpolate_factor=feature_map_interpolate_factor,
                convnext_stage=convnext_stage,
            )

            spatial_bpd_map = val_bpds.reshape(out_shape)

            padded_features = F.pad(
                spatial_bpd_map.unsqueeze(0).unsqueeze(0),
                pad=(1, 1, 1, 1),
                mode="replicate",
            )
            native_scoremap_tensor = F.interpolate(
                padded_features,
                scale_factor=size_reduction_factor if is_convnext else anomaly_scores_interpolate_factor,
                mode="bilinear",
                align_corners=False,
            ).squeeze()
            scoremap_numpy = native_scoremap_tensor.cpu().numpy()
            bpd_maps.append(scoremap_numpy)

        val_metrics = evaluate_dataset(bpd_maps=bpd_maps, mask_paths=val_masks)
        val_aupr = val_metrics["AUPR (%)"]
        val_fpr95 = val_metrics["FPR@95TPR (%)"]
        print(
            f"Epoch {epoch+1} SMIYC Val - AUPR: {val_aupr:.2f}%, FPR@95TPR:"
            f" {val_fpr95:.2f}%"
        )

        curr_lr = scheduler.get_last_lr()[0]

        log_entry = {
            "epoch": epoch + 1,
            "train_bpd": train_bpd,
            "train_nll": train_nll,
            "train_logdet": train_logdet,
            "train_contrast": train_contrast,
            "val_aupr": val_aupr,
            "val_fpr95tpr": val_fpr95,
            "lr": curr_lr,
        }
        metrics_history.append(log_entry)

        with open(csv_log_path, "a") as f:
            f.write(
                f"{epoch+1},{train_bpd:.6f},{train_nll:.6f},{train_logdet:.6f},"
                f"{train_contrast:.6f},{val_aupr:.4f},{val_fpr95:.4f},{curr_lr:.8f}\n"
            )

        with open(json_log_path, "w") as f:
            json.dump(metrics_history, f, indent=4)

        # Early stopping logic (maximize AUPR)
        if val_aupr > (best_val_aupr + min_delta):
            print(
                f"  [+] Validation AUPR improved from {best_val_aupr:.2f}% to"
                f" {val_aupr:.2f}%. Saving best model."
            )
            best_val_aupr = val_aupr
            patience_counter = 0
            t.save(
                dict(
                    model=orig_model.state_dict(),
                    opt=opt.state_dict(),
                    epoch=epoch,
                    jet_config=resolved_jet_config,
                    class_conditional=class_conditional,
                    is_mixture=is_mixture,
                    dinov3_model_name=dinov3_model_name,
                    is_convnext= is_convnext,
                    convnext_stage=convnext_stage,
                ),
                best_checkpoint_path,
            )
        else:
            patience_counter += 1
            print(
                f"  [-] Validation AUPR did not improve. Patience:"
                f" {patience_counter}/{patience}"
            )
            if patience_counter >= patience:
                print(
                    f"\n[STOP] Early stopping triggered after {patience} epochs"
                    " without improvement!"
                )
                break

        model.train()


# if __name__ == "__main__":
#     fire.Fire(train)