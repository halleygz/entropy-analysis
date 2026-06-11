from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import load_dataset as hf_load_dataset

from config import BATCH_SIZE, CIFAR_CAT, CIFAR_DOG, CIFAR_MEAN, CIFAR_STD


class CatDogDataset(Dataset):
    """CIFAR-10 subset containing only cat (label 0) and dog (label 1)."""

    def __init__(self, hf_split, transform=None):
        self.transform = transform
        self.data = [
            item for item in hf_split
            if item["label"] in (CIFAR_CAT, CIFAR_DOG)
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item  = self.data[idx]
        image = item["img"].convert("RGB")
        label = 0 if item["label"] == CIFAR_CAT else 1
        if self.transform:
            image = self.transform(image)
        return image, label


def get_loaders():
    """Return (train_loader, test_loader) for the cat/dog subset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
    ])

    print("Loading CIFAR-10 from HuggingFace Hub...")
    hf_ds = hf_load_dataset("uoft-cs/cifar10")

    train_dataset = CatDogDataset(hf_ds["train"], transform=transform)
    test_dataset  = CatDogDataset(hf_ds["test"],  transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Training samples : {len(train_dataset)}")
    print(f"Test samples     : {len(test_dataset)}")
    return train_loader, test_loader
