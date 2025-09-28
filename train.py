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

# Albumentations package
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Other packages
import numpy as np
from tqdm import tqdm

# Import the model
from models.model import Net

# Set seed
SEED = 1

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

# Data preparation function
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
    # Fetch/load CIFAR-10 data and apply transforms
    download = False
    train = CIFAR10Albumentations(root='./data', train=True, download=download, transform=train_transforms)
    test = CIFAR10Albumentations(root='./data', train=False, download=download, transform=test_transforms)

    ## Train & Test DataLoaders ##
    # Check cuda/mps
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()

    # For reproducibility
    torch.manual_seed(SEED)
    if cuda:
        torch.cuda.manual_seed(SEED)

    # Dataloader arguments
    dataloader_args = (
        dict(shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True) if cuda
        else dict(shuffle=True, batch_size=batch_size, num_workers=num_workers) if mps
        else dict(shuffle=True, batch_size=64)
    )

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

# Model training function
def train_model(model, train_loader, test_loader, epochs):
    ## Model Params ##
    # Model summary (with cpu; no mps support)
    summary(model.cpu(), input_size=(3, 32, 32))

    # Move model to cuda/mps if available
    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available()
        else 'cpu'
    )
    print('Device =', device)
    model.to(device)

    ## Train & Test Workflows ##
    # For visualization
    train_losses = []
    test_losses = []
    train_acc = []
    test_acc = []

    # Train workflow
    def train(model, device, train_loader, optimizer, epochs):
        model.train()  # Set to train mode
        pbar = tqdm(train_loader)
        correct = 0
        processed = 0

        for batch_idx, (data, target) in enumerate(pbar):
            # Get samples
            data, target = data.to(device), target.to(device)

            # Initialize gradients to zero
            optimizer.zero_grad()

            # Predict using model
            y_pred = model(data)

            # Calculate loss
            loss = F.nll_loss(y_pred, target)
            train_losses.append(loss)

            # Backpropagation
            loss.backward()
            optimizer.step()

            # Calculate accuracy
            pred = y_pred.argmax(dim=1, keepdim=True)  # Get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            processed += len(data)

            # Update tqdm progress bar
            pbar.set_description(desc= f'Loss={loss.item():.4f} Batch_id={batch_idx} Accuracy={100*correct/processed:.2f}')
            train_acc.append(100*correct/processed)

    # Test workflow
    def test(model, device, test_loader):
        model.eval()  # Set to evaluation mode
        test_loss = 0
        correct = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()  # Sum up batch loss
                pred = output.argmax(dim=1, keepdim=True)  # Get the index of the max log-probability
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_loader.dataset)  # Average loss
        test_losses.append(test_loss)

        print('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
            test_loss, correct, len(test_loader.dataset),
            100. * correct / len(test_loader.dataset)
            ))
        test_acc.append(100. * correct / len(test_loader.dataset))
    
    ## Training & Testing the Model ##
    # Model training and results
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    for epoch in range(epochs):
        print(f'EPOCH: {epoch} | LR: {scheduler.get_last_lr()[0]:.6f}')
        train(model, device, train_loader, optimizer, epoch)
        scheduler.step()
        test(model, device, test_loader)
    
    return train_losses, test_losses, train_acc, test_acc

# Main function
if __name__ == '__main__':    
    # Prepare data
    train_loader, test_loader = prepare_data(batch_size=128, num_workers=4)

    # Initialize the model
    model = Net()

    # Train the model
    _ = train_model(model=model, train_loader=train_loader, test_loader=test_loader, epochs=80)