from src.train import train
import torch as t
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="CLI configurations for JeT training")
parser.add_argument(
    "--epochs",
    type=int,
    default=100,
    help="Number of training epochs",
)
parser.add_argument(
    "--block_depth",
    type=int,
    default=2,
    help="Depth of inner block subnets",
)
parser.add_argument(
    "--coupling_layers",
    type=int,
    default=8,
    help="Number of coupling layers",
)
parser.add_argument(
    "--tag_name",
    type=str,
    default="",
    help="Experiment tag name appended to checkpoints & metric logs",
)
parser.add_argument(
    "--class_conditional",
    action="store_true",
    help="Enable class-conditional embedding in single-backbone JeT",
)
parser.add_argument(
    "--class_mixture_jet",
    action="store_true",
    help="Enable ClassMixtureJet (independent flow per metaclass)",
)
parser.add_argument(
    "--weighted_attention",
    action="store_true",
    help="Enable 2D spatial Gaussian weighted attention on the final coupling layer",
)
parser.add_argument(
    "--num_classes",
    type=int,
    default=7,
    help="Number of semantic classes (defaults to 7 for --class_conditional)",
)
parser.add_argument(
    "--labels_path_train",
    type=str,
    default="dataset/cityscapes/gtFine_trainIds_metaclasses_16/train",
    help="Directory containing (H/16, W/16) purity label masks",
)

args = parser.parse_args()

is_mixture = args.class_mixture_jet
is_conditional = args.class_conditional or is_mixture

if args.num_classes is not None:
    num_classes = args.num_classes
else:
    num_classes = 7

if args.labels_path_train is not None:
    labels_path_train = args.labels_path_train
else:
    labels_path_train = (
        "dataset/cityscapes/gtFine_trainIds_metaclasses_16/train"
    )

device = "cuda" if t.cuda.is_available() else "cpu"

jet_config = dict(
    patch_size=1,
    patch_dim=384,
    n_patches=9,
    coupling_layers=args.coupling_layers,
    block_depth=args.block_depth,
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

if __name__ == "__main__":
    val_dir = Path("dataset/dataset_AnomalyTrack")
    labels_path = labels_path_train if is_conditional else None

    train(
        jet_config=jet_config,
        weighted_attention=args.weighted_attention,
        image_batch_size=32,
        batch_size=512,
        accumulate_steps=16,
        device=device,
        epochs=args.epochs,
        warmup_percentage=0.1,
        max_grad_norm=1.0,
        learning_rate=5e-5,
        weight_decay=1e-4,
        adam_betas=(0.9, 0.95),
        features_path_train="dataset/cityscapes/cityscapes_dinov3_vits_features/train",
        labels_path_train=labels_path,
        num_workers=2,
        patch_stride=3,
        checkpoint_path=f"jet_dino_{args.tag_name}.pt",
        best_checkpoint_path=f"best_jet_dino_{args.tag_name}.pt",
        log_dir="logs",
        patience=5,
        min_delta=0.05,
        metrics=f"metrics_{args.tag_name}",
        val_dir=val_dir,
    )