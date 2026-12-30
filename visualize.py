"""
Qualitative Visualization Script for GroundingDINO V2
======================================================
Run inference on a single image and draw predicted boxes.

Usage:
    python visualize.py \
        --checkpoint ./pretrained_weights/groundingdino_swinb_cogcoor.pth \
        --image ./data/coco/val2017/000000000139.jpg \
        --text "person . car . dog . chair . tv ." \
        --output ./output_vis.jpg \
        --threshold 0.25
"""

import torch
import argparse
import os

from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torchvision.transforms as T

from grounding_dino_v2 import GroundingDINOV2
from tools.load_checkpoint_v2 import load_checkpoint_v2
from tools.eval_coco import build_caption_and_positive_map, token_idx_to_class


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_image(image_path: str):
    """Load and preprocess image with GroundingDINO resize rules."""
    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size

    scale = 800 / min(orig_w, orig_h)
    if max(orig_w, orig_h) * scale > 1333:
        scale = 1333 / max(orig_w, orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    img_resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = transform(img_resized)
    return tensor, (orig_w, orig_h), img


def draw_boxes(image_pil, boxes, labels, scores, output_path="output.jpg"):
    """Draw bounding boxes on image and save."""
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image_pil)

    unique_labels = sorted(set(labels))
    colors = plt.cm.rainbow(torch.linspace(0, 1, len(unique_labels)).numpy())
    label_to_color = {lbl: colors[i] for i, lbl in enumerate(unique_labels)}

    for box, label, score in zip(boxes, labels, scores):
        cx, cy, bw, bh = box
        x = (cx - bw / 2) * image_pil.width
        y = (cy - bh / 2) * image_pil.height
        w = bw * image_pil.width
        h = bh * image_pil.height

        color = label_to_color[label]
        rect = patches.Rectangle((x, y), w, h, linewidth=2,
                                  edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x, y - 5, f"{label}: {score:.2f}", color='white', fontsize=10,
                bbox=dict(facecolor=color, alpha=0.7, edgecolor='none'))

    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    print(f"Saved visualization to {output_path}")
    plt.close()


@torch.no_grad()
def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Build model
    print("Loading model...")
    model = GroundingDINOV2().to(device)
    if args.checkpoint:
        load_checkpoint_v2(model, args.checkpoint, verbose=False)
    else:
        print("WARNING: Using random weights!")
    model.eval()

    # Load image
    print(f"Loading image: {args.image}")
    image_tensor, orig_size, image_pil = load_image(args.image)
    image_tensor = image_tensor.unsqueeze(0).to(device)  # [1, 3, H, W]

    # Build caption and positive map
    class_names = [c.strip() for c in args.text.split(".") if c.strip()]
    if not class_names:
        raise ValueError("Provide at least one phrase")
    caption, positive_map = build_caption_and_positive_map(model.tokenizer, class_names)
    caption += " ."

    print(f"Caption: {caption}")
    results = model.predict(image_tensor, [caption], confidence_threshold=args.threshold)

    boxes = results[0]["boxes"].cpu()
    scores = results[0]["scores"].cpu()
    labels_idx = results[0]["labels"].cpu()

    labels = []
    for token_idx in labels_idx.tolist():
        cls_idx = token_idx_to_class(token_idx, positive_map) if positive_map else -1
        labels.append(class_names[cls_idx] if cls_idx >= 0 else "?")

    if len(boxes) > 0:
        print(f"Found {len(boxes)} predictions above threshold {args.threshold}")
        for lbl, scr in zip(labels[:10], scores[:10]):
            print(f"  {lbl}: {scr:.3f}")
        draw_boxes(image_pil, boxes, labels, scores, output_path=args.output)
    else:
        print("No predictions above threshold.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="pretrained_weights/groundingdino_swinb_cogcoor.pth",
                        help="Path to pretrained .pth")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--text", required=True,
                        help="Text prompt (e.g. 'person . car . dog .')")
    parser.add_argument("--output", default="output_vis.jpg", help="Output image path")
    parser.add_argument("--threshold", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    main(args)
