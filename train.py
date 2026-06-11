import torch
import torch.optim as optim

from config import DEVICE, EPOCHS, LR
from loss import CustomCrossEntropyLoss


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (logits.argmax(dim=1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits = model(images)
            loss   = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            correct    += (logits.argmax(dim=1) == labels).sum().item()
            total      += images.size(0)
    return total_loss / total, correct / total


def run_training(model, train_loader, test_loader):
    """Train for EPOCHS epochs. Returns (train_losses, val_losses, train_accs, val_accs)."""
    criterion = CustomCrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    print("\n" + "=" * 60)
    print(" Training")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc = evaluate(model, test_loader, criterion)
        scheduler.step(va_loss)

        train_losses.append(tr_loss); train_accs.append(tr_acc)
        val_losses.append(va_loss);   val_accs.append(va_acc)

        print(
            f"Epoch {epoch:2d}/{EPOCHS}  "
            f"Train Loss: {tr_loss:.4f}  Train Acc: {tr_acc*100:.1f}%  |  "
            f"Val Loss: {va_loss:.4f}  Val Acc: {va_acc*100:.1f}%"
        )

    print("Training complete.")
    return train_losses, val_losses, train_accs, val_accs
