"""CPU-safe C23 FaceForensics++ extraction, training, and evaluation pipeline.

Reads source videos in place from ``FF_Dataset/FaceForensics++_C23`` and writes
balanced face crops and reports under ``results/``. Use ``--smoke-test`` for a
generated-data check; synthetic outputs are not research results.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageDraw
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4
import timm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_FAKE_CLASSES = (
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
    "DeepFakeDetection",
)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_dataset(data_dir: Path, smoke_test: bool) -> list[tuple[Any, int]]:
    if smoke_test:
        samples: list[tuple[Any, int]] = []
        for label in (0, 1):
            for index in range(6):
                rng = np.random.default_rng(1000 * label + index)
                pixels = rng.integers(30, 226, size=(128, 128, 3), dtype=np.uint8)
                image = Image.fromarray(pixels)
                draw = ImageDraw.Draw(image)
                color = (240, 40, 40) if label else (30, 40, 240)
                draw.ellipse((24 + index, 26, 104, 106), fill=color)
                samples.append((image, label))
        return samples

    samples = []
    for folder, label in ((data_dir / "real", 0), (data_dir / "fake", 1)):
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {folder}. Extract/organize face crops under "
                "<dataset>/extracted_faces/{real,fake}. See README for the required layout."
            )
        samples.extend((path, label) for path in sorted(folder.rglob("*"))
                       if path.suffix.lower() in IMAGE_EXTENSIONS)
    counts = [sum(label == expected for _, label in samples) for expected in (0, 1)]
    if min(counts) < 3:
        raise ValueError(f"Need at least 3 readable images in each class; found real={counts[0]}, fake={counts[1]}.")
    return samples


def split_dataset_indices(
    samples: list[tuple[Any, int]], labels: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split by source video (rather than extracted frame) to prevent leakage."""
    video_groups: dict[str, list[int]] = {}
    for index, (source, _label) in enumerate(samples):
        if isinstance(source, Image.Image):
            key = f"synthetic-{index}"
        else:
            name = Path(source).name
            key = name.rsplit("_frame", 1)[0] if "_frame" in name else Path(source).stem
        video_groups.setdefault(key, []).append(index)
    group_names = np.asarray(list(video_groups))
    group_labels = np.asarray([labels[video_groups[name][0]] for name in group_names])
    train_groups, remaining_groups = train_test_split(
        group_names, test_size=0.30, random_state=seed, stratify=group_labels
    )
    remaining_labels = np.asarray([labels[video_groups[name][0]] for name in remaining_groups])
    val_groups, test_groups = train_test_split(
        remaining_groups, test_size=0.50, random_state=seed, stratify=remaining_labels
    )
    to_indices = lambda groups: np.asarray(
        [index for name in groups for index in video_groups[name]], dtype=np.int64
    )
    return to_indices(train_groups), to_indices(val_groups), to_indices(test_groups)


class FaceDataset(Dataset):
    def __init__(self, samples: list[tuple[Any, int]], image_size: int):
        self.samples = samples
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source, label = self.samples[index]
        image = source.copy() if isinstance(source, Image.Image) else Image.open(source).convert("RGB")
        image = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tensor = (tensor - MEAN) / STD
        return tensor, torch.tensor(label, dtype=torch.float32)


def make_model(name: str, pretrained: bool) -> nn.Module:
    if name == "efficientnet_b4":
        weights = EfficientNet_B4_Weights.DEFAULT if pretrained else None
        model = efficientnet_b4(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    return timm.create_model("legacy_xception", pretrained=pretrained, num_classes=1)


def set_trainable(model: nn.Module, name: str, phase: int) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if name == "efficientnet_b4":
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        if phase == 2:
            for parameter in model.features[-1].parameters():
                parameter.requires_grad = True
    else:
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        if phase == 2:
            for parameter in model.block12.parameters():
                parameter.requires_grad = True


def train_phase(
    model: nn.Module,
    name: str,
    phase: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
) -> list[dict[str, float]]:
    set_trainable(model, name, phase)
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = optim.AdamW(trainable, lr=1e-3 if phase == 1 else 1e-5)
    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).reshape(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += ((logits.detach() >= 0) == labels.bool()).sum().item()
            total += labels.numel()
        model.eval()
        val_loss_sum = 0.0
        val_total = 0
        val_correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                val_logits = model(images).reshape(-1)
                val_loss_sum += criterion(val_logits, labels).item() * labels.numel()
                val_correct += ((val_logits >= 0) == labels.bool()).sum().item()
                val_total += labels.numel()
        record = {
            "loss": total_loss / max(total, 1),
            "accuracy": correct / max(total, 1),
            "val_loss": val_loss_sum / max(val_total, 1),
            "val_accuracy": val_correct / max(val_total, 1),
        }
        history.append(record)
        logging.info("%s stage %d epoch %d/%d loss=%.4f acc=%.3f val_loss=%.4f",
                     name, phase, epoch + 1, epochs, record["loss"], record["accuracy"], record["val_loss"])
    return history


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(device)).reshape(-1)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)


def extract_video_faces(
    dataset_root: Path,
    output_root: Path,
    frames_per_video: int,
    videos_per_class: int,
    fake_classes: tuple[str, ...],
    seed: int,
) -> int:
    """Extract a deterministic, balanced subset without moving source videos."""
    import cv2
    from facenet_pytorch import MTCNN

    dataset_root = dataset_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    real_dir = dataset_root / "original"
    if not real_dir.is_dir():
        raise FileNotFoundError(f"Real video directory not found: {real_dir}")
    missing_fake_dirs = [name for name in fake_classes if not (dataset_root / name).is_dir()]
    if missing_fake_dirs:
        raise FileNotFoundError(f"Missing fake video directories under {dataset_root}: {missing_fake_dirs}")

    def find_videos(folder: Path) -> list[Path]:
        return sorted(
            (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
            key=lambda path: path.as_posix().lower(),
        )

    rng = random.Random(seed)
    video_sets: list[tuple[int, str, list[Path]]] = []
    real_videos = find_videos(real_dir)
    if not real_videos:
        raise FileNotFoundError(f"No supported videos found inside {real_dir}")
    real_count = min(videos_per_class, len(real_videos))
    video_sets.append((0, "original", sorted(rng.sample(real_videos, real_count))))

    per_fake_class = videos_per_class // len(fake_classes)
    remainder = videos_per_class % len(fake_classes)
    for class_index, class_name in enumerate(fake_classes):
        available = find_videos(dataset_root / class_name)
        requested = per_fake_class + (1 if class_index < remainder else 0)
        if len(available) < requested:
            raise ValueError(f"{class_name} has {len(available)} videos; {requested} required for the balanced subset.")
        video_sets.append((1, class_name, sorted(rng.sample(available, requested))))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = MTCNN(keep_all=True, device=device)
    logging.info("Source dataset (read-only): %s", dataset_root)
    logging.info("Balanced subset: %d real + %d fake clips over %d manipulation classes; %d frames/clip",
                 len(video_sets[0][2]), sum(len(videos) for _, _, videos in video_sets[1:]),
                 len(fake_classes), frames_per_video)
    saved = 0
    for label, category, videos in video_sets:
        class_name = "fake" if label else "real"
        destination = output_root / class_name
        destination.mkdir(parents=True, exist_ok=True)
        for video_number, video_path in enumerate(videos, start=1):
            capture = cv2.VideoCapture(str(video_path))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count <= 0:
                capture.release()
                continue
            indices = np.unique(np.linspace(0, frame_count - 1, frames_per_video, dtype=int))
            for frame_index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, bgr = capture.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                boxes, scores, landmarks = detector.detect(rgb, landmarks=True)
                if boxes is None or scores is None or not len(boxes):
                    continue
                face_index = int(np.argmax(scores))
                if scores[face_index] is None or scores[face_index] < 0.90:
                    continue
                left_eye, right_eye = landmarks[face_index][:2]
                angle = float(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
                center = (float((left_eye[0] + right_eye[0]) / 2), float((left_eye[1] + right_eye[1]) / 2))
                rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
                aligned = cv2.warpAffine(rgb, rotation, (rgb.shape[1], rgb.shape[0]))
                x1, y1, x2, y2 = boxes[face_index]
                center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                width, height = (x2 - x1) * 1.3, (y2 - y1) * 1.3
                x1 = max(0, int(center_x - width / 2))
                y1 = max(0, int(center_y - height / 2))
                x2 = min(rgb.shape[1], int(center_x + width / 2))
                y2 = min(rgb.shape[0], int(center_y + height / 2))
                crop = aligned[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                # Include class and relative parent to prevent duplicate C23 stems overwriting crops.
                video_key = f"{category}_{video_path.parent.name}_{video_path.stem}"
                filename = f"{video_key}_frame{frame_index:06d}.jpg"
                output_path = destination / filename
                if not output_path.is_file() and cv2.imwrite(str(output_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)):
                    saved += 1
            if video_number % 10 == 0 or video_number == len(videos):
                logging.info("%s videos: %d/%d; extracted faces so far: %d", category, video_number, len(videos), saved)
            capture.release()
        logging.info("MTCNN processed %d %s videos from %s", len(videos), class_name, category)
    logging.info("MTCNN alignment used eye landmarks and a 1.3x bounding-box margin")
    return saved


def gradcam_overlay(model: nn.Module, image: torch.Tensor, device: torch.device) -> np.ndarray:
    target_layer = model.features[-1] if hasattr(model, "features") else model.act3
    activations: list[torch.Tensor] = []

    def save_activation(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        output.retain_grad()
        activations.append(output)

    handle = target_layer.register_forward_hook(save_activation)
    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model(image.unsqueeze(0).to(device)).reshape(-1)
    logits.sum().backward()
    handle.remove()
    activation = activations[0][0].detach()
    gradient = activations[0].grad[0].detach().mean(dim=(1, 2))
    heatmap = torch.relu((activation * gradient[:, None, None]).sum(dim=0))
    heatmap /= heatmap.max().clamp_min(1e-8)
    heatmap = torch.nn.functional.interpolate(
        heatmap[None, None], size=(image.shape[-2], image.shape[-1]), mode="bilinear", align_corners=False
    )[0, 0].cpu().numpy()
    rgb = (image.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    colored = plt.get_cmap("jet")(heatmap)[..., :3]
    return np.uint8(np.clip(0.58 * rgb + 0.42 * colored, 0, 1) * 255)


def save_artifacts(
    result_dir: Path,
    test_samples: list[tuple[Any, int]],
    image_size: int,
    models: dict[str, nn.Module],
    probabilities: dict[str, np.ndarray],
    labels: np.ndarray,
    histories: dict[str, list[dict[str, float]]],
    device: torch.device,
    dataset_summary: dict[str, Any],
) -> dict[str, float]:
    result_dir.mkdir(parents=True, exist_ok=True)
    ensemble = 0.5 * probabilities["xception"] + 0.5 * probabilities["efficientnet_b4"]
    predicted = (ensemble >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1_score": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, ensemble) if len(np.unique(labels)) == 2 else float("nan"),
        "ensemble_weights": {"xception": 0.5, "efficientnet_b4": 0.5},
        "individual_models": {},
        "test_samples": int(len(labels)),
        "note": "Smoke-test metrics use generated synthetic images and are not research results." if any(isinstance(item[0], Image.Image) for item in test_samples) else "",
        "dataset": dataset_summary,
    }
    for model_name, model_probabilities in probabilities.items():
        model_predictions = (model_probabilities >= 0.5).astype(int)
        metrics["individual_models"][model_name] = {
            "accuracy": accuracy_score(labels, model_predictions),
            "precision": precision_score(labels, model_predictions, zero_division=0),
            "recall": recall_score(labels, model_predictions, zero_division=0),
            "f1_score": f1_score(labels, model_predictions, zero_division=0),
            "roc_auc": roc_auc_score(labels, model_probabilities) if len(np.unique(labels)) == 2 else float("nan"),
        }
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"],
             xlabel="Predicted", ylabel="Actual", title="Weighted Ensemble Confusion Matrix")
    for (row, col), value in np.ndenumerate(matrix):
        axis.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(result_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for model_name in ("xception", "efficientnet_b4"):
        losses, val_losses, accuracies, val_accuracies = [], [], [], []
        for phase in (1, 2):
            values = histories[f"{model_name}_stage{phase}"]
            losses.extend(item["loss"] for item in values)
            val_losses.extend(item["val_loss"] for item in values)
            accuracies.extend(item["accuracy"] for item in values)
            val_accuracies.extend(item["val_accuracy"] for item in values)
        epochs = range(1, len(losses) + 1)
        axes[0, 0].plot(epochs, losses, marker="o", label=model_name)
        axes[0, 1].plot(epochs, val_losses, marker="o", label=model_name)
        axes[1, 0].plot(epochs, accuracies, marker="o", label=model_name)
        axes[1, 1].plot(epochs, val_accuracies, marker="o", label=model_name)
    axes[0, 0].set(title="Training Loss", xlabel="Epoch", ylabel="BCE loss")
    axes[0, 1].set(title="Validation Loss", xlabel="Epoch", ylabel="BCE loss")
    axes[1, 0].set(title="Training Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05))
    axes[1, 1].set(title="Validation Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05))
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(result_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    cam_dataset = FaceDataset(test_samples, image_size=299)
    cam_image, _ = cam_dataset[0]
    cam = gradcam_overlay(models["xception"], cam_image, device)
    plt.imsave(result_dir / "gradcam_sample.png", cam)

    with (result_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with (result_dir / "metrics.log").open("w", encoding="utf-8") as file:
        file.write("Weighted ensemble (Xception 0.5 + EfficientNet-B4 0.5)\n")
        for key in ("accuracy", "precision", "recall", "roc_auc", "f1_score"):
            file.write(f"{key}: {metrics[key]:.4f}\n")
        for model_name, values in metrics["individual_models"].items():
            file.write(f"{model_name}: " + ", ".join(f"{key}={value:.4f}" for key, value in values.items()) + "\n")
        file.write(f"confusion_matrix [real,fake]: {matrix.tolist()}\n")
        if metrics["note"]:
            file.write(f"WARNING: {metrics['note']}\n")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("FF_Dataset/FaceForensics++_C23"),
                        help="Existing Kaggle C23 dataset root; videos are read in place.")
    parser.add_argument("--data-dir", type=Path, default=Path("results/extracted_faces"),
                        help="Destination for extracted face crops (does not alter the source dataset).")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=5)
    parser.add_argument("--training-source", choices=("custom_dataset", "faceforensics_dataset"), default="custom_dataset",
                        help="Set faceforensics_dataset only when training on the licensed FaceForensics++ dataset.")
    parser.add_argument("--extract-videos", action="store_true", help="Extract aligned faces from FF++ videos before training.")
    parser.add_argument("--frames-per-video", type=int, default=3)
    parser.add_argument("--videos-per-class", type=int, default=48,
                        help="Balanced videos per binary label; fake videos are split evenly across the listed fake classes.")
    parser.add_argument("--fake-classes", type=str, default=",".join(DEFAULT_FAKE_CLASSES),
                        help="Comma-separated fake class folder names under the C23 dataset root.")
    parser.add_argument("--smoke-test", action="store_true", help="Use generated synthetic images; outputs are not research results.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size or (2 if device.type == "cpu" else 16)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        batch_size = min(batch_size, 2)
    logging.info("device=%s cuda_available=%s batch_size=%d", device, torch.cuda.is_available(), batch_size)
    if args.smoke_test:
        stage1_epochs = stage2_epochs = 1
    else:
        stage1_epochs, stage2_epochs = args.stage1_epochs, args.stage2_epochs
    fake_classes = tuple(name.strip() for name in args.fake_classes.split(",") if name.strip())
    if not fake_classes and not args.smoke_test:
        parser.error("--fake-classes must include at least one class when extracting videos")
    if args.extract_videos:
        extract_video_faces(
            args.dataset_root,
            args.data_dir,
            args.frames_per_video,
            args.videos_per_class,
            fake_classes,
            seed=42,
        )
    samples = collect_dataset(args.data_dir, args.smoke_test)
    labels = np.asarray([label for _, label in samples], dtype=np.int64)
    train_idx, val_idx, test_idx = split_dataset_indices(samples, labels, seed=42)
    dataset_summary = {
        "source_root": "synthetic smoke-test" if args.smoke_test else str(args.dataset_root),
        "training_faces": int(len(train_idx)),
        "validation_faces": int(len(val_idx)),
        "test_faces": int(len(test_idx)),
        "total_faces": int(len(samples)),
        "real_faces": int(np.sum(labels == 0)),
        "fake_faces": int(np.sum(labels == 1)),
        "split_grouping": "by source video",
        "frames_per_video": args.frames_per_video if args.extract_videos else None,
        "videos_per_binary_class": args.videos_per_class if args.extract_videos else None,
        "fake_classes": list(fake_classes) if args.extract_videos else None,
        "seed": 42,
    }
    logging.info("dataset split by source video: train=%d val=%d test=%d faces", len(train_idx), len(val_idx), len(test_idx))

    model_specs = {"efficientnet_b4": 224, "xception": 299}
    models: dict[str, nn.Module] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, size in model_specs.items():
        logging.info("initializing %s input=%dx%d pretrained=%s", name, size, size, not args.smoke_test)
        model = make_model(name, pretrained=not args.smoke_test)
        train_loader = DataLoader(FaceDataset([samples[i] for i in train_idx], size), batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(FaceDataset([samples[i] for i in val_idx], size), batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(FaceDataset([samples[i] for i in test_idx], size), batch_size=batch_size, shuffle=False, num_workers=0)
        histories[name] = {}
        histories[name]["stage1"] = train_phase(model, name, 1, train_loader, val_loader, device, stage1_epochs)
        histories[name]["stage2"] = train_phase(model, name, 2, train_loader, val_loader, device, stage2_epochs)
        probabilities[name] = predict(model, test_loader, device)
        models[name] = model
        logging.info("%s test forward pass OK (%d samples)", name, len(test_idx))

    # Flatten phase histories for artifact generation.
    flattened = {f"{name}_stage{phase}": histories[name][f"stage{phase}"]
                 for name in histories for phase in (1, 2)}
    metrics = save_artifacts(args.results_dir, [samples[i] for i in test_idx], 299, models,
                             probabilities, labels[test_idx], flattened, device, dataset_summary)
    for key in ("accuracy", "precision", "recall", "roc_auc", "f1_score"):
        logging.info("%s=%.4f", key, metrics[key])
    checkpoint_dir = args.results_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_source = "synthetic_smoke_test" if args.smoke_test else args.training_source
    for model_name, model in models.items():
        torch.save({
            "state_dict": model.cpu().state_dict(),
            "metadata": {
                "training_source": training_source,
                "smoke_test": args.smoke_test,
                "architecture": model_name,
            },
        }, checkpoint_dir / f"{model_name}.pth")
        logging.info("checkpoint saved: %s", checkpoint_dir / f"{model_name}.pth")
    logging.info("artifacts saved to %s", args.results_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
