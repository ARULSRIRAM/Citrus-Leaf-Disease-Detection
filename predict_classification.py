import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import create_model


def main():
    parser = argparse.ArgumentParser(
        description="Classify a citrus leaf image using the trained model."
    )
    parser.add_argument("image", type=Path, help="Image file to classify")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/classification/best_model.pth"),
        help="Trained classifier checkpoint",
    )
    parser.add_argument(
        "--top-k", type=int, default=3,
        help="Number of highest-scoring classes to display",
    )
    parser.add_argument(
        "--label",
        help="Optional known class label, for checking a labeled test image",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    classes = checkpoint["classes"]

    model = create_model(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image_transform = transforms.Compose([
        transforms.Resize((192, 192)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ])

    with Image.open(args.image) as source:
        image = image_transform(source.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(image), dim=1)[0]

    top_k = min(args.top_k, len(classes))
    scores, indices = probabilities.topk(top_k)

    print(f"Image: {args.image}")
    print(f"Predicted disease: {classes[indices[0].item()]}")
    print("Top predictions:")
    for score, index in zip(scores.tolist(), indices.tolist()):
        print(f"  {classes[index]}: {score * 100:.2f}%")

    if args.label:
        normalize = lambda value: " ".join(value.replace("_", " ").casefold().split())
        is_correct = normalize(args.label) == normalize(classes[indices[0].item()])
        print(f"Expected label: {args.label}")
        print(f"Correct: {is_correct}")


if __name__ == "__main__":
    main()