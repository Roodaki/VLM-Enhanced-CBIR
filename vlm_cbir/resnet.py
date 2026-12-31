"""ResNet-50, the classic photo-only rival, trained like the ConvNeXt rival (convnext.py).

ImageNet-1k weights V1 of torchvision, pooled 2,048 values. LoRA was made for linear layers and
ResNet has none, so the whole network is trained, as is usual for it. The running averages of its
batch normalisation stay as released: batches of 64 are small, and the contrastive losses must not
read other photos of the batch through them.
"""

import torch
import torchvision

from .convnext import ConvNextWithText


class ResNetWithText(ConvNextWithText):
    image_adapters = ""

    def load_image(self):
        image = torchvision.models.resnet50(weights="IMAGENET1K_V1")
        image.num_features, image.fc = image.fc.in_features, torch.nn.Identity()
        return image

    def blocks(self):
        im = self.image
        return [b for layer in (im.layer1, im.layer2, im.layer3, im.layer4) for b in layer]

    def train(self, mode=True):
        super().train(mode)
        self.image.eval()  # batch normalisation only; ResNet has no dropout
        return self
