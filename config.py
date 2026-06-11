import torch

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE  = 64
EPOCHS      = 15
LR          = 1e-3

CIFAR_CAT   = 3
CIFAR_DOG   = 5
CLASS_NAMES = ["cat", "dog"]

CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD  = [0.2023, 0.1994, 0.2010]
