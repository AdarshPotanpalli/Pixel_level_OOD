from src.inference import run_patch_inference
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image
import os
from dotenv import load_dotenv
from pathlib import Path
from src.util import evaluate_dataset
import argparse

CONVNEXT_SIZE_REDUCTION_FACTORS = {1: 4, 2: 8, 3: 16, 4: 32}

parser = argparse.ArgumentParser(description="CLI configurations for JeT inference")

parser.add_argument(
    "--class_conditional",
    action="store_true",
    help="Enable class-conditional embedding in single-backbone JeT inference",
)
parser.add_argument(
    "--class_mixture_jet",
    action="store_true",
    help="Enable ClassMixtureJet (independent flow per metaclass) inference",
)
parser.add_argument(
    "--weighted_attention",
    action="store_true",
    help="Enable 2D spatial Gaussian weighted attention on the final coupling layer",
)
parser.add_argument(
    "--num_classes",
    type=int,
    default=19,
    help="Number of semantic classes (defaults to 7 for --class_mixture_jet, 19 for --class_conditional)",
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="src/best_jet_dino_8M_10epochs_Vits_randomCrop_noisedrop_Image_dataset.pt",
    help="Path to the trained JeT / ClassMixtureJet checkpoint",
)
parser.add_argument(
    "--dinov3_model_name",
    type=str,
    default="facebook/dinov3-vits16-pretrain-lvd1689m",
    help="HuggingFace DINOv3 backbone name matching the checkpoint (e.g., vits16, vitb16, vitl16, convnext-large)",
)
parser.add_argument(
    "--convnext_stage",
    type=int,
    choices=[1, 2, 3, 4],
    default=None,
    help="ConvNeXt feature stage to extract (1-4). Only applicable when --dinov3_model_name is a ConvNeXt model.",
)
parser.add_argument(
    "--threshold",
    type=float,
    default=None,
    help="BPD threshold above which heatmap regions are drawn (defaults to dataset Threshold@95TPR if omitted)",
)

args = parser.parse_args()

load_dotenv()

# Validate --convnext_stage
is_convnext = "convnext" in args.dinov3_model_name.lower()
if is_convnext and args.convnext_stage is None:
    parser.error(
        "--convnext_stage (1, 2, 3, or 4) is required when using a ConvNeXt model."
    )
if not is_convnext and args.convnext_stage is not None:
    parser.error(
        f"--convnext_stage={args.convnext_stage} is only valid for ConvNeXt models, not '{args.dinov3_model_name}'."
    )
convnext_stage = args.convnext_stage if is_convnext else None

INFERENCE_OVER_A_SINGLE_IMAGE = False

is_mixture = args.class_mixture_jet
is_conditional = args.class_conditional or is_mixture
num_classes = args.num_classes if args.num_classes is not None else (7 if is_mixture else 19)

jet_config = dict(
    patch_size=1,
    patch_dim=384,
    n_patches=9,
    coupling_layers=16,
    block_depth=4,
    block_width=192,
    num_heads=3,
    scale_factor=2.0,
    class_conditional=is_conditional,
    is_mixture=is_mixture,
    weighted_attention=args.weighted_attention,
    num_classes=num_classes,
    coupling_types=(
        "channels", "channels",
        "channels", "channels",
        # "spatial",
    ),
    spatial_coupling_projs=(
        "checkerboard", "checkerboard-inv",
        "vstripes", "vstripes-inv",
        "hstripes", "hstripes-inv",
    ),
)


def compute_bpd_score_map(
    JET_CHECKPOINT: str,
    SAMPLE_IMAGE: str,
    image_interpolate_factor=2,
    feature_map_interpolate_factor=2,
    anomaly_scores_interpolate_factor=4,
    patch_batch_size=256,
):
    bpds, nlls, logits, logdets, out_shape = run_patch_inference(
        image_path=SAMPLE_IMAGE,
        jet_model_path=JET_CHECKPOINT,
        jet_config=jet_config,
        weighted_attention=args.weighted_attention,
        dinov3_model_name=args.dinov3_model_name,
        patch_batch_size=patch_batch_size,
        hf_token=os.getenv("HF_TOKEN"),
        image_interpolate_factor=image_interpolate_factor,
        feature_map_interpolate_factor=feature_map_interpolate_factor,
        convnext_stage=convnext_stage,
    )

    spatial_bpd_map = bpds.reshape(out_shape)

    padded_features = F.pad(
        spatial_bpd_map.unsqueeze(0).unsqueeze(0),
        pad=(1, 1, 1, 1),
        mode="replicate",
    )

    score_scale_factor = (
        CONVNEXT_SIZE_REDUCTION_FACTORS[convnext_stage] // feature_map_interpolate_factor
        if is_convnext
        else anomaly_scores_interpolate_factor
    )
    native_heatmap_tensor = F.interpolate(
        padded_features,
        scale_factor=score_scale_factor,
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    heatmap_numpy = native_heatmap_tensor.cpu().numpy()

    print("\n[SUMMARY] Image Processing Complete:")
    print(f"  - Valid Unfold Shape:     {out_shape}")
    print(f"  - Restored DINO Grid:     {list(padded_features.shape[-2:])}")
    print(f"  - Final Heatmap Matrix:   {heatmap_numpy.shape}")

    return heatmap_numpy


def save_thresholded_heatmap(
    SAMPLE_IMAGE: str,
    heatmap_numpy: np.ndarray,
    output_png: str,
    threshold: float,
    global_vmax: float = None,
):
    orig_img = Image.open(SAMPLE_IMAGE).convert("RGB")

    masked_heatmap = np.ma.masked_less_equal(heatmap_numpy, threshold)

    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad(alpha=0.0)

    vmax = float(global_vmax) if global_vmax is not None else float(heatmap_numpy.max())
    if vmax <= threshold:
        vmax = threshold + 1e-4
    vmin = min(float(heatmap_numpy.min()), threshold - 1e-4)

    norm = TwoSlopeNorm(vmin=vmin, vcenter=threshold, vmax=vmax)

    plt.figure(figsize=(15, 7))
    plt.imshow(orig_img)
    im = plt.imshow(
        masked_heatmap,
        cmap=cmap,
        norm=norm,
        alpha=0.65,
    )

    cbar = plt.colorbar(im, label=f"Bits Per Dimension (Yellow = Threshold {threshold:.4f})")
    cbar.ax.axhline(threshold, color="black", linewidth=1.5, linestyle="--")

    if is_mixture:
        mode_str = f"ClassMixtureJet ({num_classes} Metaclasses)"
    elif is_conditional:
        mode_str = f"Class-Conditional JeT ({num_classes} Classes)"
    else:
        mode_str = "Unconditioned JeT"

    plt.title(f"{mode_str} Anomaly Regions Beyond Threshold ({threshold:.4f})")
    plt.axis("off")

    plt.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  - Successfully saved thresholded heatmap to: {output_png}")


def inference_and_interpolation(
    JET_CHECKPOINT: str,
    SAMPLE_IMAGE: str,
    output_png: str,
    threshold: float = None,
    image_interpolate_factor=2,
    feature_map_interpolate_factor=2,
    anomaly_scores_interpolate_factor=4,
    patch_batch_size=256,
):
    heatmap_numpy = compute_bpd_score_map(
        JET_CHECKPOINT=JET_CHECKPOINT,
        SAMPLE_IMAGE=SAMPLE_IMAGE,
        image_interpolate_factor=image_interpolate_factor,
        feature_map_interpolate_factor=feature_map_interpolate_factor,
        anomaly_scores_interpolate_factor=anomaly_scores_interpolate_factor,
        patch_batch_size=patch_batch_size,
    )

    active_threshold = float(np.percentile(heatmap_numpy, 95)) if threshold is None else threshold
    save_thresholded_heatmap(
        SAMPLE_IMAGE=SAMPLE_IMAGE,
        heatmap_numpy=heatmap_numpy,
        output_png=output_png,
        threshold=active_threshold,
        global_vmax=1,  # prevent small regions just above threshold from saturating to red
    )

    return heatmap_numpy


if __name__ == "__main__":
    SAMPLE_IMAGE = "dataset/dataset_AnomalyTrack/images/validation0000.jpg"
    # SAMPLE_IMAGE = "dataset/cityscapes/leftImg8bit/test/berlin/berlin_000000_000019_leftImg8bit.png"
    JET_CHECKPOINT = args.checkpoint

    # ===================== Anomaly Track Validation set ======================
    # img_dir = Path("dataset/dataset_AnomalyTrack/images")
    # sample_images = sorted(str(p) for p in img_dir.glob("validation*.jpg"))

    # label_dir = Path("dataset/dataset_AnomalyTrack/labels_masks")
    # label_masks = sorted(str(p) for p in label_dir.glob("*_labels_semantic_color.png"))
    # ============================Road Anomaly ================================
    img_dir = Path("dataset/RoadAnomaly/frames")
    sample_images = sorted(str(p) for p in img_dir.glob("*.webp"))

    label_dir = Path("dataset/RoadAnomaly/frames")
    label_masks = sorted(str(p) for p in label_dir.glob("*.labels/labels_semantic_color.png"))

    if INFERENCE_OVER_A_SINGLE_IMAGE:
        output_filename = f"{Path(SAMPLE_IMAGE).stem}_overlay.png"
        score_map = inference_and_interpolation(
            JET_CHECKPOINT=JET_CHECKPOINT,
            SAMPLE_IMAGE=SAMPLE_IMAGE,
            output_png=output_filename,
            threshold=args.threshold,
            image_interpolate_factor=1,
            feature_map_interpolate_factor=1,
            anomaly_scores_interpolate_factor=16,
        )

        ## evaluation metrics on a single image ----------
        # evaluation_metrics = evaluate_dataset(
        #     bpd_maps=[score_map],
        #     mask_paths=["dataset/dataset_AnomalyTrack/labels_masks/validation0000_labels_semantic_color.png"],
        # )
        # print(evaluation_metrics)

    else:
        anomaly_score_maps = []
        for sample_image in sample_images:
            score_map = compute_bpd_score_map(
                JET_CHECKPOINT=JET_CHECKPOINT,
                SAMPLE_IMAGE=sample_image,
                image_interpolate_factor=1,
                feature_map_interpolate_factor=1,
                anomaly_scores_interpolate_factor=16,
            )
            anomaly_score_maps.append(score_map)

        evaluation_metrics = evaluate_dataset(
            bpd_maps=anomaly_score_maps,
            mask_paths=label_masks,
            ood= [255, 69, 0],
            non_ood= [0, 0, 0]
        )
        print(evaluation_metrics)

        plot_threshold = (
            args.threshold
            if args.threshold is not None
            else evaluation_metrics["Threshold@95TPR"]
        )
        global_vmax = float(np.percentile(np.concatenate([m.ravel() for m in anomaly_score_maps]), 99.9))

        for sample_image, score_map in zip(sample_images, anomaly_score_maps):
            output_filename = f"{Path(sample_image).stem}_overlay.png"
            save_thresholded_heatmap(
                SAMPLE_IMAGE=sample_image,
                heatmap_numpy=score_map,
                output_png=output_filename,
                threshold=plot_threshold,
                global_vmax=global_vmax,
            )