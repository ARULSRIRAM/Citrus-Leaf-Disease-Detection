import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import create_model


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders(data_dir, batch_size, num_workers):
    data_dir = Path(data_dir)

    # ---------------------------------------------------------
    # TRAIN TRANSFORMS
    # Reduced from 224 -> 192 to reduce RTX 2050 VRAM usage
    # ---------------------------------------------------------
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),

        transforms.RandomResizedCrop(
            192,
            scale=(0.80, 1.0)
        ),

        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),

        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
            hue=0.03
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # ---------------------------------------------------------
    # VALIDATION / TEST TRANSFORMS
    # ---------------------------------------------------------
    eval_tf = transforms.Compose([
        transforms.Resize((192, 192)),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    train_ds = datasets.ImageFolder(
        data_dir / "train",
        transform=train_tf
    )

    val_ds = datasets.ImageFolder(
        data_dir / "val",
        transform=eval_tf
    )

    test_ds = datasets.ImageFolder(
        data_dir / "test",
        transform=eval_tf
    )

    if (
        train_ds.classes != val_ds.classes
        or train_ds.classes != test_ds.classes
    ):
        raise ValueError(
            "train/val/test class folders do not match."
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return (
        train_ds,
        val_ds,
        test_ds,
        train_loader,
        val_loader,
        test_loader,
    )


def class_weights_from_dataset(dataset):
    counts = np.bincount(
        [y for _, y in dataset.samples],
        minlength=len(dataset.classes)
    ).astype(np.float32)

    weights = (
        counts.sum()
        / (len(counts) * np.maximum(counts, 1))
    )

    weights = weights / weights.mean()

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    train=True
):
    model.train(train)

    total_loss = 0.0
    y_true = []
    y_pred = []

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if train:
            optimizer.zero_grad(
                set_to_none=True
            )

        # -----------------------------------------------------
        # MIXED PRECISION
        # This reduces GPU memory usage.
        # -----------------------------------------------------
        with autocast(
            device_type="cuda",
            enabled=(device.type == "cuda")
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        if train:

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            scaler.step(optimizer)

            scaler.update()

        total_loss += (
            loss.item() * images.size(0)
        )

        y_true.extend(
            labels.detach()
            .cpu()
            .numpy()
        )

        y_pred.extend(
            logits.argmax(1)
            .detach()
            .cpu()
            .numpy()
        )

    avg_loss = (
        total_loss
        / len(loader.dataset)
    )

    acc = accuracy_score(
        y_true,
        y_pred
    )

    return avg_loss, acc


@torch.no_grad()
def predict(model, loader, device):
    model.eval()

    y_true = []
    y_pred = []

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        # Use AMP during testing as well
        with autocast(
            device_type="cuda",
            enabled=(device.type == "cuda")
        ):
            logits = model(images)

        preds = logits.argmax(1)

        y_true.extend(
            labels.numpy()
        )

        y_pred.extend(
            preds.cpu().numpy()
        )

    return (
        np.array(y_true),
        np.array(y_pred)
    )


def main():

    parser = argparse.ArgumentParser()

    # ---------------------------------------------------------
    # DATA
    # ---------------------------------------------------------
    parser.add_argument(
        "--data",
        default="data/classification"
    )

    # ---------------------------------------------------------
    # TRAINING SETTINGS
    # ---------------------------------------------------------
    parser.add_argument(
        "--epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1
    )

    # Stop if validation accuracy does not improve
    # for 10 consecutive epochs.
    parser.add_argument(
        "--patience",
        type=int,
        default=10
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2
    )

    parser.add_argument(
        "--out",
        default="runs/classification"
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true"
    )

    parser.add_argument(
        "--no-class-weights",
        action="store_true"
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # SEED
    # ---------------------------------------------------------
    seed_everything(42)

    # ---------------------------------------------------------
    # DEVICE
    # ---------------------------------------------------------
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # ---------------------------------------------------------
    # DATA LOADERS
    # ---------------------------------------------------------
    (
        train_ds,
        val_ds,
        test_ds,
        train_loader,
        val_loader,
        test_loader,
    ) = make_loaders(
        args.data,
        args.batch_size,
        args.num_workers
    )

    print(
        "Classes:",
        train_ds.classes
    )

    print(
        "Train:",
        len(train_ds),
        "Val:",
        len(val_ds),
        "Test:",
        len(test_ds)
    )

    print(
        "Batch size:",
        args.batch_size
    )

    print(
        "Input size: 192 x 192"
    )

    # ---------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------
    model = create_model(
        num_classes=len(train_ds.classes),
        pretrained=not args.no_pretrained
    ).to(device)

    # ---------------------------------------------------------
    # LOSS
    # ---------------------------------------------------------
    if args.no_class_weights:

        criterion = nn.CrossEntropyLoss(
            label_smoothing=args.label_smoothing
        )

    else:

        weights = class_weights_from_dataset(
            train_ds
        ).to(device)

        print(
            "Class weights:",
            weights.detach()
            .cpu()
            .numpy()
        )

        criterion = nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=args.label_smoothing
        )

    # ---------------------------------------------------------
    # OPTIMIZER
    # ---------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # ---------------------------------------------------------
    # MIXED PRECISION SCALER
    # ---------------------------------------------------------
    scaler = GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    # ---------------------------------------------------------
    # LEARNING RATE SCHEDULER
    # ---------------------------------------------------------
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # ---------------------------------------------------------
    # OUTPUT DIRECTORY
    # ---------------------------------------------------------
    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    # ---------------------------------------------------------
    # BEST MODEL TRACKING
    # ---------------------------------------------------------
    best_val = -1.0
    best_epoch = -1

    patience_counter = 0

    history = []

    # ---------------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------------
    for epoch in range(
        1,
        args.epochs + 1
    ):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            True
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            scaler,
            False
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr": optimizer.param_groups[0]["lr"]
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss {train_loss:.4f} "
            f"Acc {train_acc * 100:.2f}% | "
            f"Val Loss {val_loss:.4f} "
            f"Acc {val_acc * 100:.2f}% | "
            f"LR {row['lr']:.2e}"
        )

        # -----------------------------------------------------
        # SAVE BEST MODEL
        # -----------------------------------------------------
        if val_acc > best_val:

            best_val = val_acc
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": train_ds.classes,
                    "best_val_accuracy": best_val,
                    "epoch": epoch,
                },
                out / "best_model.pth"
            )

            print(
                f"  -> Best model saved "
                f"(Val Acc: {best_val * 100:.2f}%)"
            )

        else:

            patience_counter += 1

        # -----------------------------------------------------
        # EARLY STOPPING
        # -----------------------------------------------------
        if patience_counter >= args.patience:

            print(
                "\nEarly stopping."
            )

            print(
                f"Best validation accuracy: "
                f"{best_val * 100:.2f}% "
                f"at epoch {best_epoch}"
            )

            break

    # ---------------------------------------------------------
    # SAVE TRAINING HISTORY
    # ---------------------------------------------------------
    with open(
        out / "history.json",
        "w"
    ) as f:

        json.dump(
            history,
            f,
            indent=2
        )

    # ---------------------------------------------------------
    # LOAD BEST MODEL
    # ---------------------------------------------------------
    checkpoint = torch.load(
        out / "best_model.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    print(
        "\nLoaded best model from epoch:",
        checkpoint["epoch"]
    )

    # ---------------------------------------------------------
    # TEST
    # ---------------------------------------------------------
    y_true, y_pred = predict(
        model,
        test_loader,
        device
    )

    # ---------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------
    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    # ---------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------
    results = {

        "best_validation_accuracy":
            float(best_val),

        "best_epoch":
            int(best_epoch),

        "test_accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred
                )
            ),

        "weighted_precision":
            float(precision),

        "weighted_recall":
            float(recall),

        "weighted_f1":
            float(f1),

        "macro_precision":
            float(macro_p),

        "macro_recall":
            float(macro_r),

        "macro_f1":
            float(macro_f1),

        "classification_report":
            classification_report(
                y_true,
                y_pred,
                target_names=train_ds.classes,
                output_dict=True,
                zero_division=0
            ),

        "confusion_matrix":
            confusion_matrix(
                y_true,
                y_pred
            ).tolist()
    }

    # ---------------------------------------------------------
    # SAVE TEST RESULTS
    # ---------------------------------------------------------
    with open(
        out / "test_results.json",
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=2
        )

    # ---------------------------------------------------------
    # PRINT FINAL RESULTS
    # ---------------------------------------------------------
    print(
        "\n"
        + "=" * 60
    )

    print(
        "FINAL TEST RESULTS"
    )

    print(
        "=" * 60
    )

    print(
        f"Best Validation Accuracy: "
        f"{best_val * 100:.2f}%"
    )

    print(
        f"Best Epoch: "
        f"{best_epoch}"
    )

    print(
        f"Test Accuracy: "
        f"{results['test_accuracy'] * 100:.2f}%"
    )

    print(
        f"Weighted Precision: "
        f"{precision * 100:.2f}%"
    )

    print(
        f"Weighted Recall: "
        f"{recall * 100:.2f}%"
    )

    print(
        f"Weighted F1: "
        f"{f1 * 100:.2f}%"
    )

    print(
        f"Macro Precision: "
        f"{macro_p * 100:.2f}%"
    )

    print(
        f"Macro Recall: "
        f"{macro_r * 100:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{macro_f1 * 100:.2f}%"
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=train_ds.classes,
            digits=4,
            zero_division=0
        )
    )

    print(
        "Confusion Matrix:"
    )

    print(
        confusion_matrix(
            y_true,
            y_pred
        )
    )

    print(
        "\nResults saved to:",
        out
    )


if __name__ == "__main__":
    main()