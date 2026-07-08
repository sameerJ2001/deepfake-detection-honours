import os
import gc
import argparse

# MPS fallback shim (must run before torch import). Some ops in ViT's
# attention backward fail on Apple Silicon MPS with the cryptic
# "view size is not compatible..." error. This flag tells PyTorch to
# fall back to CPU for any op the MPS backend can't run.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, random_split, Subset

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from transformers import ViTModel, ViTImageProcessor

from models import ImprovedDeepfakeDataset
from vit_models import ImprovedViTClassifier


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate(model, dataloader, criterion, device):
    # Temporarily disable training augmentation on the underlying dataset
    # so val/test are evaluated on clean images.
    base = dataloader.dataset
    while hasattr(base, "dataset"):
        base = base.dataset
    saved_train = getattr(base, "train", None)
    if saved_train is not None:
        base.train = False

    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    try:
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        if len(all_labels) == 0:
            return 0.0, 0.0, {"precision": 0, "recall": 0, "f1": 0, "confusion_matrix": None}

        accuracy = 100 * sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average="weighted", zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)
        metrics = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": cm,
        }
        return running_loss / max(1, len(dataloader)), accuracy, metrics
    finally:
        if saved_train is not None:
            base.train = saved_train


def train_model(model, train_loader, val_loader, device, class_weights,
                num_epochs=10, ckpt_name="vit_best_model.pth", patience=5,
                base_lr=1e-5, max_lr=5e-5):
    print("\nStarting training...")
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=0.1,
    )

    # Only optimise params that need gradients (matters for --freeze-vit)
    trainable = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable,
        lr=base_lr,
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )

    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=num_epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.3,
        anneal_strategy="cos",
    )

    best_val_acc = 0
    best_val_loss = float("inf")
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for i, (images, labels) in enumerate(progress_bar):
            try:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                progress_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100*correct/max(1,total):.2f}%",
                    "lr": f"{scheduler.get_last_lr()[0]:.6f}",
                })
            except Exception as e:
                print(f"\nError in batch {i}: {e}")
                continue

        train_loss = running_loss / max(1, len(train_loader))
        train_acc = 100 * correct / max(1, total)

        val_loss, val_acc, val_metrics = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"\nEpoch {epoch+1}: train loss {train_loss:.4f}, train acc {train_acc:.2f}% | "
              f"val loss {val_loss:.4f}, val acc {val_acc:.2f}%")
        print(f"Val metrics: precision={val_metrics['precision']:.4f} "
              f"recall={val_metrics['recall']:.4f} f1={val_metrics['f1']:.4f}")

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "accuracy": val_acc,
                "metrics": val_metrics,
            }, ckpt_name)
            print(f"Saved new best ViT model -> {ckpt_name} (val acc {val_acc:.2f}%)")

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}.")
            break

    plot_history(history, "vit_training_history.png")
    return best_val_acc, history


def plot_history(history, filename):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Training and Validation Loss (ViT)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Accuracy")
    plt.plot(history["val_acc"], label="Val Accuracy")
    plt.title("Training and Validation Accuracy (ViT)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_confusion(cm, filename):
    if cm is None:
        return
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix (ViT)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(filename)
    plt.close()


def visualize_saliency(model, dataloader, device, num_samples=8, out_file="vit_saliency.png"):
    # Gradient-based saliency: |d(predicted-class score)/d(input)|, max over channels.
    model.eval()

    base = dataloader.dataset
    while hasattr(base, "dataset"):
        base = base.dataset
    saved_train = getattr(base, "train", None)
    if saved_train is not None:
        base.train = False

    try:
        collected_imgs, collected_lbls = [], []
        for images, labels in dataloader:
            collected_imgs.append(images)
            collected_lbls.append(labels)
            if sum(x.shape[0] for x in collected_imgs) >= num_samples:
                break
        if not collected_imgs:
            print("No data available for visualisation.")
            return

        images = torch.cat(collected_imgs, dim=0)[:num_samples].to(device)
        labels = torch.cat(collected_lbls, dim=0)[:num_samples].to(device)

        images = images.detach().clone().requires_grad_(True)

        outputs = model(images)
        preds = outputs.argmax(dim=1)
        scores = outputs.gather(1, preds.unsqueeze(1)).squeeze(1)

        model.zero_grad()
        scores.sum().backward()

        sal = images.grad.detach().abs().max(dim=1).values
        sal_min = sal.view(sal.size(0), -1).min(dim=1).values.view(-1, 1, 1)
        sal_max = sal.view(sal.size(0), -1).max(dim=1).values.view(-1, 1, 1)
        sal = (sal - sal_min) / (sal_max - sal_min + 1e-8)

        n = images.shape[0]
        fig, axes = plt.subplots(n, 2, figsize=(8, 3 * n))
        if n == 1:
            axes = axes.reshape(1, 2)
        cls = {0: "Real", 1: "Fake"}

        for i in range(n):
            img = images[i].detach().cpu().permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            heat = sal[i].cpu().numpy()

            true_lbl = cls[int(labels[i])]
            pred_lbl = cls[int(preds[i])]
            ok = "OK" if labels[i] == preds[i] else "WRONG"

            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"True: {true_lbl} | Pred: {pred_lbl} ({ok})")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(img)
            axes[i, 1].imshow(heat, cmap="hot", alpha=0.5)
            axes[i, 1].set_title("Saliency (gradient based)")
            axes[i, 1].axis("off")

        plt.tight_layout()
        plt.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved saliency visualisation -> {out_file}")
    finally:
        if saved_train is not None:
            base.train = saved_train


def smoothgrad_saliency(model, dataloader, device, num_samples=8,
                        n_noise=25, noise_std=0.15,
                        out_file="vit_saliency_smoothgrad.png"):
    # SmoothGrad: average input-gradient saliency over n_noise lightly
    # noised copies of each input. Reduces the gradient noise that
    # vanilla saliency suffers from and produces cleaner attribution
    # maps. See Smilkov et al. (2017) "SmoothGrad: removing noise by
    # adding noise".
    model.eval()

    base = dataloader.dataset
    while hasattr(base, "dataset"):
        base = base.dataset
    saved_train = getattr(base, "train", None)
    if saved_train is not None:
        base.train = False

    try:
        collected_imgs, collected_lbls = [], []
        for images, labels in dataloader:
            collected_imgs.append(images)
            collected_lbls.append(labels)
            if sum(x.shape[0] for x in collected_imgs) >= num_samples:
                break
        if not collected_imgs:
            print("No data available for SmoothGrad.")
            return

        images = torch.cat(collected_imgs, dim=0)[:num_samples].to(device)
        labels = torch.cat(collected_lbls, dim=0)[:num_samples].to(device)

        with torch.no_grad():
            base_outputs = model(images)
            preds = base_outputs.argmax(dim=1)

        smoothed = torch.zeros(images.shape[0], images.shape[2],
                               images.shape[3], device=device)
        for _ in range(n_noise):
            noise = torch.randn_like(images) * noise_std
            noisy = (images + noise).detach().clone().requires_grad_(True)
            outputs = model(noisy)
            scores = outputs.gather(1, preds.unsqueeze(1)).squeeze(1)
            model.zero_grad()
            grads = torch.autograd.grad(scores.sum(), noisy)[0]
            smoothed += grads.detach().abs().max(dim=1).values
        smoothed /= n_noise

        sal_min = smoothed.view(smoothed.size(0), -1).min(dim=1).values.view(-1, 1, 1)
        sal_max = smoothed.view(smoothed.size(0), -1).max(dim=1).values.view(-1, 1, 1)
        smoothed = (smoothed - sal_min) / (sal_max - sal_min + 1e-8)

        n = images.shape[0]
        fig, axes = plt.subplots(n, 2, figsize=(8, 3 * n))
        if n == 1:
            axes = axes.reshape(1, 2)
        cls = {0: "Real", 1: "Fake"}

        for i in range(n):
            img = images[i].detach().cpu().permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            heat = smoothed[i].cpu().numpy()

            true_lbl = cls[int(labels[i])]
            pred_lbl = cls[int(preds[i])]
            ok = "OK" if labels[i] == preds[i] else "WRONG"

            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"True: {true_lbl} | Pred: {pred_lbl} ({ok})")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(img)
            axes[i, 1].imshow(heat, cmap="hot", alpha=0.5)
            axes[i, 1].set_title(f"SmoothGrad (n={n_noise}, sigma={noise_std})")
            axes[i, 1].axis("off")

        plt.tight_layout()
        plt.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved SmoothGrad visualisation -> {out_file}")
    finally:
        if saved_train is not None:
            base.train = saved_train


def fgsm_attack(model, images, labels, epsilon):
    # Untargeted FGSM: x_adv = x + eps * sign(grad of CE loss w.r.t. x)
    images = images.detach().clone().requires_grad_(True)
    outputs = model(images)
    loss = nn.functional.cross_entropy(outputs, labels)
    grad = torch.autograd.grad(loss, images)[0]
    adv = images + epsilon * grad.sign()
    return adv.detach()


def evaluate_under_attack(model, dataloader, device, epsilon):
    base = dataloader.dataset
    while hasattr(base, "dataset"):
        base = base.dataset
    saved_train = getattr(base, "train", None)
    if saved_train is not None:
        base.train = False

    correct = 0
    total = 0
    try:
        model.eval()
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            if epsilon > 0:
                adv = fgsm_attack(model, images, labels, epsilon)
            else:
                adv = images

            with torch.no_grad():
                preds = model(adv).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    finally:
        if saved_train is not None:
            base.train = saved_train

    return 100 * correct / max(1, total)


def save_attack_examples(model, dataloader, device, epsilon, num=8, out_file="vit_fgsm_examples.png"):
    base = dataloader.dataset
    while hasattr(base, "dataset"):
        base = base.dataset
    saved_train = getattr(base, "train", None)
    if saved_train is not None:
        base.train = False

    try:
        images, labels = next(iter(dataloader))
        images = images[:num].to(device)
        labels = labels[:num].to(device)

        model.eval()
        with torch.no_grad():
            clean_pred = model(images).argmax(dim=1)
        adv = fgsm_attack(model, images, labels, epsilon)
        with torch.no_grad():
            adv_pred = model(adv).argmax(dim=1)

        cls = {0: "Real", 1: "Fake"}
        fig, axes = plt.subplots(num, 2, figsize=(8, 3 * num))
        if num == 1:
            axes = axes.reshape(1, 2)

        for i in range(num):
            ci = images[i].detach().cpu().permute(1, 2, 0).numpy()
            ci = (ci - ci.min()) / (ci.max() - ci.min() + 1e-8)
            ai = adv[i].detach().cpu().permute(1, 2, 0).numpy()
            ai = (ai - ai.min()) / (ai.max() - ai.min() + 1e-8)

            axes[i, 0].imshow(ci)
            axes[i, 0].set_title(f"Clean  true={cls[int(labels[i])]}  pred={cls[int(clean_pred[i])]}")
            axes[i, 0].axis("off")
            axes[i, 1].imshow(ai)
            axes[i, 1].set_title(f"FGSM eps={epsilon}  pred={cls[int(adv_pred[i])]}")
            axes[i, 1].axis("off")

        plt.tight_layout()
        plt.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved adversarial examples -> {out_file}")
    finally:
        if saved_train is not None:
            base.train = saved_train


def plot_robustness_curve(epsilons, accuracies, out_file="vit_fgsm_curve.png"):
    plt.figure(figsize=(8, 5))
    plt.plot(epsilons, accuracies, marker="o", linewidth=2)
    plt.xlabel("FGSM epsilon")
    plt.ylabel("Test accuracy (%)")
    plt.title("Adversarial robustness of fine-tuned ViT to FGSM")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved robustness curve -> {out_file}")


def preview_text_masking(masked_dataset, num_samples=6, out_file="text_mask_preview.png"):
    # Pull a few raw images and run them through the dataset's masker
    # so we can sanity-check the masking visually before training.
    rng = np.random.RandomState(0)
    indices = rng.permutation(len(masked_dataset.valid_files))[:num_samples].tolist()

    fig, axes = plt.subplots(num_samples, 2, figsize=(8, 3 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, 2)

    from PIL import Image as _Image
    for row, ds_idx in enumerate(indices):
        real_idx = masked_dataset.valid_files[ds_idx]
        img_name = masked_dataset.metadata.iloc[real_idx]["Filename"]
        img_path = os.path.join(masked_dataset.image_dir, img_name)

        try:
            with _Image.open(img_path) as img:
                original = img.convert("RGB")
            masked = masked_dataset._mask_text_regions(original)

            label = masked_dataset.metadata.iloc[real_idx]["Ground Truth"]

            axes[row, 0].imshow(original)
            axes[row, 0].set_title(f"Original ({label})")
            axes[row, 0].axis("off")
            axes[row, 1].imshow(masked)
            axes[row, 1].set_title("After text masking")
            axes[row, 1].axis("off")
        except Exception as e:
            axes[row, 0].text(0.5, 0.5, f"error: {e}", ha="center")
            axes[row, 0].axis("off")
            axes[row, 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved text-masking preview -> {out_file}")


def main():
    set_seed(42)

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--sanity", action="store_true", help="Run a tiny end-to-end sanity pass")
    parser.add_argument("--subset-size", type=int, default=60, help="Subset size for --sanity")
    parser.add_argument("--cpu", action="store_true", help="Force training on CPU")
    parser.add_argument("--freeze-vit", action="store_true", help="Freeze backbone, train head only")
    parser.add_argument("--base-lr", type=float, default=1e-5, help="Base learning rate")
    parser.add_argument("--max-lr", type=float, default=5e-5, help="Max learning rate for OneCycleLR")
    parser.add_argument("--visualize", action="store_true", help="Generate saliency maps from checkpoint")
    parser.add_argument("--ckpt", type=str, default="vit_best_model.pth", help="Checkpoint file")
    parser.add_argument("--mask-text", action="store_true", help="Use text-overlay masking dataset")
    parser.add_argument("--preview-masking", action="store_true", help="Preview text masking and exit")
    parser.add_argument("--attack", action="store_true", help="Run FGSM adversarial robustness eval")
    parser.add_argument("--epsilons", type=str, default="0.0,0.005,0.01,0.02,0.05,0.1",
                        help="Comma-separated FGSM epsilon values")
    parser.add_argument("--smoothgrad", action="store_true",
                        help="Run SmoothGrad saliency from checkpoint (cleaner saliency)")
    parser.add_argument("--n-noise", type=int, default=25,
                        help="Number of noisy samples for SmoothGrad (default 25)")
    parser.add_argument("--noise-std", type=float, default=0.15,
                        help="Gaussian noise std for SmoothGrad (default 0.15)")
    parser.add_argument("--light-aug", action="store_true",
                        help="Use a lighter training augmentation pipeline "
                             "(horizontal flip + mild colour jitter + mild rotation only). "
                             "Saves to vit_lightaug_model.pth.")
    parser.add_argument("--low-dropout", action="store_true",
                        help="Reduce classifier-head dropout from 0.6 to 0.3 to let the "
                             "model fit the training distribution better. Combine with "
                             "--light-aug. Saves to vit_lowdrop_model.pth (or _lightaug_lowdrop).")
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()
    print(f"Using device: {device}")

    print("Loading ViT model and processor (google/vit-base-patch16-224)...")
    # attn_implementation="eager" avoids the SDPA path which has MPS backward issues.
    # add_pooling_layer=False drops the unused pooler that otherwise warns about
    # uninitialised weights.
    vit = ViTModel.from_pretrained(
        "google/vit-base-patch16-224",
        attn_implementation="eager",
        add_pooling_layer=False,
    )
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = ImprovedViTClassifier(vit).to(device)

    # Lower the head dropout if requested. Run 5 left train accuracy stuck near
    # 50%, which suggests the 0.6 default is suppressing gradient flow rather
    # than just preventing overfitting. Halving it lets the model fit better.
    if args.low_dropout:
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.3
        print("Reduced classifier-head dropout from 0.6 to 0.3.")

    if args.freeze_vit:
        frozen = 0
        for p in model.vit.parameters():
            p.requires_grad = False
            frozen += p.numel()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"ViT backbone frozen: {frozen:,} params frozen, {trainable:,} trainable.")

    base_dir = "/Users/SameerJawad/Downloads/deepfake_detection"
    image_dir = os.path.join(base_dir, "deepfake_dataset", "image-data")
    metadata_csv = os.path.join(base_dir, "deepfake_dataset", "image-metadata-publish.csv")

    if args.mask_text or args.preview_masking:
        from vit_dataset import TextMaskedDeepfakeDataset
        print("Building dataset with text-overlay masking...")
        full_dataset = TextMaskedDeepfakeDataset(
            metadata_csv, image_dir, processor, train=True, mask_text=True)
    else:
        print("Building dataset (this verifies every image first time around)...")
        full_dataset = ImprovedDeepfakeDataset(metadata_csv, image_dir, processor, train=True)

    class_weights = full_dataset.class_weights

    # Swap in a lighter augmentation pipeline if requested.
    # The heavy default pipeline (rotation 30, perspective, affine, colour jitter 0.4,
    # vertical flips, gaussian blur, sharpness) was inherited from the CLIP setup and
    # appears to over-regularise ViT, capping train accuracy near 50% in Run 2.
    if args.light_aug:
        from torchvision import transforms
        full_dataset.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(10),
        ])
        print("Using LIGHT augmentation pipeline: hflip + mild colour jitter + 10-deg rotation.")

    # Preview-masking mode
    if args.preview_masking:
        preview_text_masking(full_dataset, num_samples=6, out_file="text_mask_preview.png")
        return

    # Visualisation mode
    if args.visualize:
        if not os.path.exists(args.ckpt):
            print(f"Checkpoint not found: {args.ckpt}. Train first.")
            return
        print(f"Loading checkpoint: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded model trained to val accuracy {ckpt.get('accuracy', '?')}%")

        n = len(full_dataset)
        train_size = int(0.6 * n)
        val_size = int(0.2 * n)
        test_size = n - train_size - val_size
        _, _, test_ds = random_split(full_dataset, [train_size, val_size, test_size])
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=True)

        visualize_saliency(model, test_loader, device, num_samples=8, out_file="vit_saliency.png")
        return

    # SmoothGrad mode
    if args.smoothgrad:
        if not os.path.exists(args.ckpt):
            print(f"Checkpoint not found: {args.ckpt}. Train first.")
            return
        print(f"Loading checkpoint for SmoothGrad: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded model trained to val accuracy {ckpt.get('accuracy', '?')}%")

        n = len(full_dataset)
        train_size = int(0.6 * n)
        val_size = int(0.2 * n)
        test_size = n - train_size - val_size
        _, _, test_ds = random_split(full_dataset, [train_size, val_size, test_size])
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=True)

        smoothgrad_saliency(model, test_loader, device,
                            num_samples=8, n_noise=args.n_noise,
                            noise_std=args.noise_std,
                            out_file="vit_saliency_smoothgrad.png")
        return

    # FGSM attack mode
    if args.attack:
        if not os.path.exists(args.ckpt):
            print(f"Checkpoint not found: {args.ckpt}. Train first or pass --ckpt.")
            return
        print(f"Loading checkpoint for FGSM attack: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded model trained to val accuracy {ckpt.get('accuracy', '?')}%")

        n = len(full_dataset)
        train_size = int(0.6 * n)
        val_size = int(0.2 * n)
        test_size = n - train_size - val_size
        _, _, test_ds = random_split(full_dataset, [train_size, val_size, test_size])
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=True)

        epsilons = [float(x.strip()) for x in args.epsilons.split(",") if x.strip()]
        print(f"\nFGSM epsilons: {epsilons}")

        accs = []
        for eps in epsilons:
            print(f"\n  epsilon = {eps} ...")
            acc = evaluate_under_attack(model, test_loader, device, eps)
            print(f"  test accuracy at eps={eps}: {acc:.2f}%")
            accs.append(acc)

        plot_robustness_curve(epsilons, accs, out_file="vit_fgsm_curve.png")

        viz_eps = epsilons[len(epsilons) // 2] if epsilons else 0.02
        save_attack_examples(model, test_loader, device, viz_eps, num=8,
                             out_file="vit_fgsm_examples.png")

        print("\nFGSM robustness summary:")
        for eps, acc in zip(epsilons, accs):
            print(f"  eps={eps:<8} acc={acc:.2f}%")
        return

    # Sanity mode
    if args.sanity:
        n = min(args.subset_size, len(full_dataset))
        rng = np.random.RandomState(42)
        indices = rng.permutation(len(full_dataset))[:n].tolist()
        small = Subset(full_dataset, indices)

        train_size = max(1, int(0.7 * n))
        val_size = n - train_size
        train_ds, val_ds = random_split(small, [train_size, val_size])

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)

        print(f"\n--- SANITY MODE --- subset={n}, train={train_size}, val={val_size}, "
              f"batch={args.batch_size}, epochs=2\n")
        train_model(model, train_loader, val_loader, device, class_weights,
                    num_epochs=2, ckpt_name="vit_sanity_model.pth", patience=10,
                    base_lr=args.base_lr, max_lr=args.max_lr)
        print("\nSanity run complete.")
        return

    # Full training run: 60/20/20 split
    n = len(full_dataset)
    train_size = int(0.6 * n)
    val_size = int(0.2 * n)
    test_size = n - train_size - val_size
    train_ds, val_ds, test_ds = random_split(full_dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # Use a separate checkpoint name when masking is on so we don't clobber Run 2's model.
    # Compose the checkpoint name from the active flags so previous runs are preserved.
    if args.mask_text:
        ckpt_name = "vit_masked_model.pth"
    elif args.light_aug and args.low_dropout:
        ckpt_name = "vit_lightaug_lowdrop_model.pth"
    elif args.light_aug:
        ckpt_name = "vit_lightaug_model.pth"
    elif args.low_dropout:
        ckpt_name = "vit_lowdrop_model.pth"
    else:
        ckpt_name = "vit_best_model.pth"

    best_acc, _ = train_model(model, train_loader, val_loader, device, class_weights,
                              num_epochs=args.epochs, ckpt_name=ckpt_name,
                              base_lr=args.base_lr, max_lr=args.max_lr)

    print(f"\nLoading best ViT checkpoint for final test evaluation: {ckpt_name}")
    ckpt = torch.load(ckpt_name, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    _, test_acc, test_metrics = evaluate(model, test_loader, criterion, device)

    print("\nFinal results")
    print(f"  Best validation accuracy: {best_acc:.2f}%")
    print(f"  Test accuracy:            {test_acc:.2f}%")
    print(f"  Test metrics: precision={test_metrics['precision']:.4f} "
          f"recall={test_metrics['recall']:.4f} f1={test_metrics['f1']:.4f}")

    plot_confusion(test_metrics["confusion_matrix"], "vit_confusion_matrix.png")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
