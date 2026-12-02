"""
Step 2: Train the Bidirectional LSTM + Attention motion-sign classifier.

Reads .npy sequences from data/<sign>/, applies motion augmentation on the training
split, trains the PyTorch model, and saves models/isl_motion_lstm.pt + models/labels.json.
"""

import argparse
import json
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

import config
from utils.augment import augment_sequence
from utils.model import ISLMotionLSTM, get_device, save_checkpoint


def load_dataset() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not config.DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data directory not found: {config.DATA_DIR}. Run 1_collect_data.py first."
        )

    sign_dirs = sorted([d for d in config.DATA_DIR.iterdir() if d.is_dir()])
    labels: List[str] = []
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for sign_dir in sign_dirs:
        files = sorted(sign_dir.glob("*.npy"))
        if not files:
            continue
        class_idx = len(labels)
        labels.append(sign_dir.name)
        for f in files:
            arr = np.load(f).astype(np.float32)
            if arr.shape != (config.SEQUENCE_LENGTH, config.FEATURE_DIM):
                print(f"[WARN] Skipping {f.name}: expected {(config.SEQUENCE_LENGTH, config.FEATURE_DIM)}, got {arr.shape}")
                continue
            X_list.append(arr)
            y_list.append(class_idx)

    if len(labels) < 2:
        raise ValueError(
            f"Need at least 2 sign folders with .npy clips in {config.DATA_DIR}, found {len(labels)}."
        )

    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64), labels


def train(epochs: int, batch_size: int, lr: float, augment_factor: int) -> None:
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    rng = np.random.default_rng(config.RANDOM_SEED)

    X, y, labels = load_dataset()
    print(f"Loaded {len(X)} motion clips across {len(labels)} classes: {labels}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=config.VAL_SPLIT, random_state=config.RANDOM_SEED, stratify=y
    )

    # Augment training split only (prevents validation leakage)
    if augment_factor > 0:
        aug_X = [X_train]
        aug_y = [y_train]
        for _ in range(augment_factor):
            aug_batch = np.stack([augment_sequence(seq, rng) for seq in X_train], axis=0)
            aug_X.append(aug_batch)
            aug_y.append(y_train.copy())
        X_train = np.concatenate(aug_X, axis=0)
        y_train = np.concatenate(aug_y, axis=0)

    print(f"Training samples (with augmentation): {len(X_train)} | Validation samples: {len(X_val)}")

    device = get_device()
    print(f"Using device: {device}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    model = ISLMotionLSTM(
        input_dim=config.FEATURE_DIM,
        num_classes=len(labels),
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * bx.size(0)
            train_correct += (logits.argmax(dim=1) == by).sum().item()
            train_total += bx.size(0)
        scheduler.step()

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx).argmax(dim=1)
                val_correct += (preds == by).sum().item()
                val_total += bx.size(0)

        val_acc = val_correct / max(1, val_total)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            train_acc = train_correct / max(1, train_total)
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Loss: {train_loss / train_total:.4f} | "
                f"Train Acc: {train_acc * 100:5.1f}% | "
                f"Val Acc: {val_acc * 100:5.1f}%"
            )

    # Restore best weights & evaluate
    model.load_state_dict(best_state)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for bx, _ in val_loader:
            all_preds.append(model(bx.to(device)).argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(all_preds, axis=0)

    print(f"\nBest Validation Accuracy: {best_val_acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=labels, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    meta = {
        "input_dim": config.FEATURE_DIM,
        "sequence_length": config.SEQUENCE_LENGTH,
        "hidden_size": config.HIDDEN_SIZE,
        "num_layers": config.NUM_LAYERS,
        "dropout": config.DROPOUT,
        "best_val_acc": round(float(best_val_acc), 4),
    }
    save_checkpoint(config.MODEL_PATH, model, labels, meta)
    config.LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"\nSaved model to {config.MODEL_PATH}")
    print("Next step: python 3_realtime_predict.py")


def main():
    parser = argparse.ArgumentParser(description="Train ISL motion-sign LSTM classifier.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--augment", type=int, default=config.AUGMENT_FACTOR)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.lr, args.augment)


if __name__ == "__main__":
    main()
