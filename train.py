## Initial Setup ##
# Import torch packages
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchsummary import summary
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import CosineAnnealingLR

# Albumentation package
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Other packages
import numpy as np
from tqdm import tqdm

# Set seed
SEED = 1

def prepare_data(batch_size=128, num_workers=4):
    ## Data Transformations ##
    # Train data transformations (albumentations)
    train_transforms = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.0625,  # up to ~6% shift
            scale_limit=0.10,  # ±10% zoom
            rotate_limit=15,  # ±10° rotation
            p=0.5
        ),
        A.CoarseDropout(
            num_holes_range=(1, 1),
            hole_height_range=(16, 16),
            hole_width_range=(16, 16),
            fill=(0.4914, 0.4822, 0.4465),
            fill_mask=None,
            p=0.5
        ),
        A.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
        ToTensorV2()
    ])

    # Test data transformations (albumentations)
    test_transforms = A.Compose([
        A.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
        ToTensorV2()
    ])

    ## Train & Test Datasets ##
    # CIFAR-10 dataset wrapper for albumentations augmentation
    class CIFAR10Albumentations(datasets.CIFAR10):
        def __init__(self, root, train=True, transform=None, download=False):
            super().__init__(root=root, train=train, download=download)
            self.aug = transform

        def __getitem__(self, idx):
            img, label = super().__getitem__(idx)
            img = np.array(img)  # PIL → NumPy (HWC)
            if self.aug:
                img = self.aug(image=img)['image']
            return img, label

    # Fetch CIFAR-10 data and apply transforms
    train = CIFAR10Albumentations(root='./data', train=True, download=True, transform=train_transforms)
    test = CIFAR10Albumentations(root='./data', train=False, download=True, transform=test_transforms)

    ## Train & Test DataLoaders ##
    # Check CUDA
    cuda = torch.cuda.is_available()
    print("CUDA Available?", cuda)

    # For reproducibility
    torch.manual_seed(SEED)
    if cuda:
        torch.cuda.manual_seed(SEED)

    # Dataloader arguments
    dataloader_args = dict(shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True) if cuda else dict(shuffle=True, batch_size=64)

    # Train dataloader
    train_loader = torch.utils.data.DataLoader(train, **dataloader_args)

    # Test dataloader
    test_loader = torch.utils.data.DataLoader(test, **dataloader_args)

    # Batch size
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    print(images.shape)
    print(labels.shape)

    return train_loader, test_loader