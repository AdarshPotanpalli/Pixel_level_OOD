from src.inference import run_patch_inference
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
from dotenv import load_dotenv
from pathlib import Path
from src.util import evaluate_dataset
import argparse

parser = argparse.ArgumentParser(description="CLI configurations for JeT inference")

parser.add_argument(
    "--class_conditional",
    action="store_true",
    help="Enable class-conditional density modeling in JeT",
)

args = parser.parse_args()

load_dotenv()

INFERENCE_OVER_A_SINGLE_IMAGE = False

jet_config = dict(
    patch_size=1,
    patch_dim=384,
    n_patches=9,
    coupling_layers=16,
    block_depth=4,
    block_width=192,
    num_heads=3,
    scale_factor=2.0,
    class_conditional=args.class_conditional,
    num_classes=19,
    coupling_types=(
        "channels", "channels",
        "channels", "channels",
        # "spatial",
    ),
    spatial_coupling_projs=(
        "checkerboard", "checkerboard-inv",
        "vstripes", "vstripes-inv",
        "hstripes", "hstripes-inv",
    )
)


def inference_and_interpolation(
    JET_CHECKPOINT: str,
    SAMPLE_IMAGE: str,
    output_png: str,
    image_interpolate_factor=2,
    feature_map_interpolate_factor=2,
    anomaly_scores_interpolate_factor=4,
    patch_batch_size=256,
):
    # 1. Unpack metrics, losses, and the structural patch geometry
    bpds, nlls, logits, logdets, out_shape = run_patch_inference(
        image_path=SAMPLE_IMAGE,
        jet_model_path=JET_CHECKPOINT,
        jet_config=jet_config,
        patch_batch_size=patch_batch_size,
        hf_token=os.getenv("HF_TOKEN"),
        image_interpolate_factor=image_interpolate_factor,
        feature_map_interpolate_factor=feature_map_interpolate_factor,
    )

    # 2. Reshape into the valid sliding-window grid (e.g., 62x126)
    spatial_bpd_map = bpds.reshape(out_shape)

    # 3. Add Padding to restore the clipped boundaries (e.g., 62x126 -> 64x128)
    padded_features = F.pad(
        spatial_bpd_map.unsqueeze(0).unsqueeze(0),
        pad=(1, 1, 1, 1),
        mode="replicate",
    )

    # 4. Interpolate up to the original native image size
    native_heatmap_tensor = F.interpolate(
        padded_features,
        scale_factor=anomaly_scores_interpolate_factor,
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    heatmap_numpy = native_heatmap_tensor.cpu().numpy()

    print("\n[SUMMARY] Image Processing Complete:")
    print(f"  - Valid Unfold Shape:     {out_shape}")
    print(f"  - Restored DINO Grid:     {list(padded_features.shape[-2:])}")
    print(f"  - Final Heatmap Matrix:   {heatmap_numpy.shape}")

    # ==========================================
    # 5. Draw and Save the Visualization Heatmap
    # ==========================================
    orig_img = Image.open(SAMPLE_IMAGE).convert("RGB")

    plt.figure(figsize=(15, 7))
    plt.imshow(orig_img)
    plt.imshow(heatmap_numpy, cmap="jet", alpha=0.5)

    plt.colorbar(label="Bits Per Dimension (BPD Loss Score)")
    mode_str = "Class-Conditional" if jet_config.get("class_conditional", False) else "Unconditioned"
    plt.title(f"JeT ({mode_str}) Anomaly Prediction Distribution Heatmap")
    plt.axis("off")

    plt.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  - Successfully saved visualization heatmap array to: {output_png}")

    return heatmap_numpy


if __name__ == "__main__":
    SAMPLE_IMAGE = "dataset/dataset_AnomalyTrack/images/validation0000.jpg"
    JET_CHECKPOINT = "src/best_jet_dino_30M_100epochs.pt"

    img_dir = Path("dataset/dataset_AnomalyTrack/images")
    sample_images = sorted(str(p) for p in img_dir.glob("validation*.jpg"))

    label_dir = Path("dataset/dataset_AnomalyTrack/labels_masks")
    label_masks = sorted(str(p) for p in label_dir.glob("*_labels_semantic_color.png"))

    if INFERENCE_OVER_A_SINGLE_IMAGE:
        output_filename = f"{Path(SAMPLE_IMAGE).stem}_overlay.png"
        score_map = inference_and_interpolation(
            JET_CHECKPOINT=JET_CHECKPOINT,
            SAMPLE_IMAGE=SAMPLE_IMAGE,
            output_png=output_filename,
            image_interpolate_factor=1,
            feature_map_interpolate_factor=1,
            anomaly_scores_interpolate_factor=16,
        )
        evaluation_metrics = evaluate_dataset(
            bpd_maps=[score_map],
            mask_paths=["dataset/dataset_AnomalyTrack/labels_masks/validation0000_labels_semantic_color.png"],
        )
        print(evaluation_metrics)

    else:
        anomaly_score_maps = []
        for sample_image in sample_images:
            output_filename = f"{Path(sample_image).stem}_overlay.png"
            score_map = inference_and_interpolation(
                JET_CHECKPOINT=JET_CHECKPOINT,
                SAMPLE_IMAGE=sample_image,
                output_png=output_filename,
                image_interpolate_factor=1,
                feature_map_interpolate_factor=2,
                anomaly_scores_interpolate_factor=8,
            )
            anomaly_score_maps.append(score_map)

        evaluation_metrics = evaluate_dataset(
            bpd_maps=anomaly_score_maps,
            mask_paths=label_masks,
        )
        print(evaluation_metrics)