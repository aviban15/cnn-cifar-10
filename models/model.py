# Import packages
import torch.nn as nn
import torch.nn.functional as F

# Depthwise separable convolution block
class DWSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__()
        padding = dilation  # Maintain size

        self.block = nn.Sequential(
            # Depthwise convolution
            nn.Conv2d(
                in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=stride, padding=padding,
                groups=in_channels, dilation=dilation, bias=False
            ),
            nn.BatchNorm2d(num_features=in_channels),
            nn.ReLU(),

            # Pointwise convolution
            nn.Conv2d(
                in_channels=in_channels, out_channels=out_channels, kernel_size=1,
                padding=0, bias=False
            ),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

# Dropout value
dropout_value = 0.1

# Model architecture
class Net(nn.Module):
    # Structure of the NN
    def __init__(self):
        super().__init__()

        # Input Block
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(),
            )  # Output 32->32 | Channels 3->16 | RF 3 (jout=1)

        # CONVOLUTION BLOCK 1 (Depthwise Separable + Stride 2)
        self.convblock1 = nn.Sequential(
            DWSeparableConv(in_channels=16, out_channels=32, stride=1),
            DWSeparableConv(in_channels=32, out_channels=64, stride=2),
        )  # Output 32->16 | Channels 16->64 | RF 7 (jout=2)

        # CONVOLUTION BLOCK 2 (Depthwise Separable + Stride 2)
        self.convblock2 = nn.Sequential(
            DWSeparableConv(in_channels=64, out_channels=64, stride=1),
            DWSeparableConv(in_channels=64, out_channels=128, stride=2),
        )  # Output 16->08 | Channels 64->128 | RF 15 (jout=4)

        # CONVOLUTION BLOCK 3 (Depthwise Separable + Dilation 2)
        self.convblock3 = nn.Sequential(
            DWSeparableConv(in_channels=128, out_channels=128, stride=1),
            DWSeparableConv(in_channels=128, out_channels=192, stride=1, dilation=2),
        )  # Output 08->08 | Channels 128->192 | RF 39 (jout=4)

        # CONVOLUTION BLOCK 4 (Depthwise Separable + Stride 2)
        self.convblock4 = nn.Sequential(
            DWSeparableConv(in_channels=192, out_channels=192, stride=1),
            DWSeparableConv(in_channels=192, out_channels=256, stride=2),
        )  # Output 08->04 | Channels 192->256 | RF 55 (jout=8)

        # OUTPUT BLOCK
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            nn.Flatten()
        )  # Output 04->01 | Channels 256->256 | RF 79 (final)

        self.fc = nn.Sequential(
            nn.Dropout(dropout_value),
            nn.Linear(in_features=256, out_features=10),
        )  # Output 256->10 | RF 44+

    # Feed forward of the NN
    def forward(self, x):
        x = self.stem(x)
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.convblock4(x)
        x = self.gap(x)
        x = self.fc(x)
        return F.log_softmax(x, dim=-1)