import os
import json
import fire
import numpy as np
import torch as t
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm import tqdm
import time
import torch.nn.functional as F
from src import Jet
from src.util import bits_per_dim
from src.util import cosine_schedule
from src.util import FeatureWindowDataset, RawFeatureDataset
from transformers import AutoModel
from dotenv import load_dotenv
from pathlib import Path
from PIL import Image
from src.inference import run_patch_inference_without_logs
from src.util import evaluate_dataset

load_dotenv()
hf_token= os.getenv("HF_TOKEN")

def train(
    jet_config={}, # configuration bassed to jet
    image_batch_size=4,
    batch_size=64, 
    accumulate_steps=16, # number of mini batches accumulated before optimizer update, this means effective batch size is 64X16
    epochs=50,
    warmup_percentage=0.1, # percentage of training steps for learning rate warmup
    max_grad_norm=1.0, # max grad allowed before clipping
    learning_rate=5e-5,
    weight_decay=1e-4, # AdamW weight decay
    adam_betas=(0.9, 0.95), # coffecients of AdamW
    features_path_train="/mnt/wsl/l/train_features", # feature maps train path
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
    val_dir: str = Path("dataset/dataset_AnomalyTrack"),
    image_interpolate_factor = 1,
    feature_map_interpolate_factor = 1,
    anomaly_scores_interpolate_factor = 16
):
    t.set_float32_matmul_precision("medium")
    val_dir = Path(val_dir)
    
    # Setup logging directory and file paths
    os.makedirs(log_dir, exist_ok=True)
    csv_log_path = os.path.join(log_dir, f"{metrics}.csv")
    json_log_path = os.path.join(log_dir, f"{metrics}.json")

    if not os.path.exists(csv_log_path):
        with open(csv_log_path, "w") as f:
            f.write(
                "epoch,train_bpd,train_nll,train_logdet,val_aupr,val_fpr95tpr,lr\n"
            )

    metrics_history = []
    best_val_aupr = 0
    patience_counter = 0

    print(f"[INFO] Creating train and val dataset")
    
    dataset = RawFeatureDataset(features_path_train)
    # val_dataset = RawFeatureDataset(features_path_valid, is_train= False)
    
    # Get configuration from a sample
    sample_shape = dataset[0].shape # e.g., (64, 128, 384) -> (H, W, C)
    channels = sample_shape[-1]
    
    # FIX 1: dim_count must represent a SINGLE patch passed to the model
    patch_dim_count = 3 * 3 * channels 

    print(f"[INFO] Creating train and val dataloader")
    dataloader = DataLoader(
        dataset, batch_size=image_batch_size, num_workers=num_workers, drop_last=True,
        pin_memory=t.cuda.is_available(), shuffle=True,
    )
    # Gather validation paths once before the epoch loop
    val_images_dir = val_dir / "images"
    val_masks_dir = val_dir / "labels_masks"
    val_images = sorted(str(p) for p in val_images_dir.glob("validation*.jpg"))
    val_masks = sorted(str(p) for p in val_masks_dir.glob("*_labels_semantic_color.png"))

    print(f"[INFO] Creating JeT model based on given configuration")
    orig_model = Jet(**jet_config).to(device)
    print(f"# Params: {sum(p.numel() for p in orig_model.parameters() if p.requires_grad):,}")
    
    model = orig_model if device == "cpu" else t.compile(orig_model)
    dino_model = AutoModel.from_pretrained(dinov3_model_name, token=hf_token).to(device)


    print(f"[INFO] Configuring optimizer and lr scheduler")
    opt = t.optim.AdamW(model.parameters(), betas=adam_betas, weight_decay=weight_decay, lr=learning_rate)
    
    # Calculate exact total patch mini-batches to fix scheduler and progress bar totals
    # Unfold on (64, 128) with kernel 3, stride 1 yields: (64-3+1) * (128-3+1) = 62 * 126 = 7812 patches per image
    h, w, c = sample_shape
    patches_per_image = ((h - 3) // patch_stride + 1) * ((w - 3) // patch_stride + 1)
    batches_per_step = int(np.ceil((patches_per_image * image_batch_size) / batch_size)) # batches per image batch size
    
    total_steps = ((len(dataloader) * batches_per_step) // accumulate_steps) * epochs
    warmup_steps = int(total_steps * warmup_percentage)
    
    scheduler = cosine_schedule(
        opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps, min_lr_scale=0.01,
    )

    print(f"[INFO] Starting training loop")
    gn = 0.0 # Initialize to avoid reference errors before first update
    
    for epoch in range(epochs):
        # FIX 2: Set accurate total for the gradient update progress bar
        pbar = tqdm(total=total_steps // epochs, desc=f"Epoch {epoch+1}/{epochs}")
        
        steps = 0
        log_bpd, log_nll, log_logdet = 0.0, 0.0, 0.0
        
        # Track epoch total averages for train metrics
        epoch_train_bpd, epoch_train_nll, epoch_train_logdet = 0.0, 0.0, 0.0
        total_train_updates = 0
        
        for image_feature_map in dataloader:
            image_feature_map = image_feature_map.to(device)
            
            if patch_stride > 1:
                dy = t.randint(0, patch_stride, (1,)).item()
                dx = t.randint(0, patch_stride, (1,)).item()
                image_feature_map = image_feature_map[:, dy:, dx:, :]
            
            b, h, w, c = image_feature_map.shape
            
            x_perm = image_feature_map.permute(0, 3, 1, 2)
            patches = F.unfold(x_perm, kernel_size=3, stride=patch_stride)
            patches = patches.transpose(1, 2).reshape(-1, c, 3, 3).permute(0, 2, 3, 1).contiguous()
            
            total_image_patches = patches.shape[0]
            for i in range(0, total_image_patches, batch_size):
                x = patches[i : i + batch_size]
                
                # with t.autocast("cuda", dtype=t.float16):
                logits, logdet = model(x)
                # Use the corrected patch dimensions here
                bpd, nll, logdet = bits_per_dim(logits, logdet, patch_dim_count)
                
                bpd_scaled = bpd / accumulate_steps
                bpd_scaled.backward()
                
                log_bpd += bpd.detach().cpu().item() / accumulate_steps
                log_nll += nll.detach().cpu().item() / accumulate_steps
                log_logdet += logdet.detach().cpu().item() / accumulate_steps
                
                steps += 1
                if steps % accumulate_steps == 0:
                    gn = clip_grad_norm_(model.parameters(), max_grad_norm).cpu().item()
                    opt.step()
                    scheduler.step()
                    opt.zero_grad()
                    
                    epoch_train_bpd += log_bpd
                    epoch_train_nll += log_nll
                    epoch_train_logdet += log_logdet
                    total_train_updates += 1
                    
                    pbar.update(1)
                    lr = scheduler.get_last_lr()[0]
                    pbar.set_postfix(dict(bpd=log_bpd, nll=log_nll, logdet=log_logdet, gn=gn, lr=lr))
                    
                    log_bpd, log_nll, log_logdet = 0.0, 0.0, 0.0

        train_bpd = epoch_train_bpd / total_train_updates
        train_nll = epoch_train_nll / total_train_updates
        train_logdet = epoch_train_logdet / total_train_updates

        pbar.close()
        
        # Save Checkpoint
        model.eval()
        t.save(dict(model=orig_model.state_dict(), opt=opt.state_dict(), epoch=epoch), checkpoint_path)
        
        # ===================== Validation Loop ===========================
        
        bpd_maps = []
        for img_path in tqdm(val_images, desc= "validaitation"):
            # Reads the checkpoint you just saved at the end of the epoch
            val_bpds, _, _, _, out_shape = run_patch_inference_without_logs(
                dino_model= dino_model,
                orig_jet_model= model,
                image_path=img_path,
                image_interpolate_factor= image_interpolate_factor,
                feature_map_interpolate_factor= feature_map_interpolate_factor
            )
            
            # 2. Reshape into the valid sliding-window grid (62x126)
            spatial_bpd_map = val_bpds.reshape(out_shape)

            padded_features = F.pad(
                        spatial_bpd_map.unsqueeze(0).unsqueeze(0), 
                        pad=(1, 1, 1, 1), 
                        mode="replicate"
                    )
            native_scoremap_tensor = F.interpolate(
                        padded_features, 
                        scale_factor= anomaly_scores_interpolate_factor, 
                        mode="bilinear", 
                        align_corners=False
                    ).squeeze()
            scoremap_numpy = native_scoremap_tensor.cpu().numpy()
            bpd_maps.append(scoremap_numpy)

        # 3. Call your existing evaluate_dataset function directly
        val_metrics = evaluate_dataset(bpd_maps=bpd_maps, mask_paths=val_masks)
        val_aupr = val_metrics["AUPR (%)"]
        val_fpr95 = val_metrics["FPR@95TPR (%)"]
        print(
            f"Epoch {epoch+1} SMIYC Val - AUPR: {val_aupr:.2f}%, FPR@95TPR:"
            f" {val_fpr95:.2f}%"
        )
        
        print(f"Epoch {epoch+1} Validation Metrics - aupr: {val_aupr:.4f}, fpr95tpr: {val_fpr95:.4f}")

        # -------------------------------------------------------------
        # Log validation metrics & execute early stopping
        # -------------------------------------------------------------
        curr_lr = scheduler.get_last_lr()[0]

        log_entry = {
            "epoch": epoch + 1,
            "train_bpd": train_bpd,
            "train_nll": train_nll,
            "train_logdet": train_logdet,
            "val_aupr": val_aupr,
            "val_fpr95tpr": val_fpr95,
            "lr": curr_lr,
        }
        metrics_history.append(log_entry)

        with open(csv_log_path, "a") as f:
          f.write(
              f"{epoch+1},{train_bpd:.6f},{train_nll:.6f},{train_logdet:.6f},"
              f"{val_aupr:.4f},{val_fpr95:.4f},{curr_lr:.8f}\n"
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