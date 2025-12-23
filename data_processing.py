import torchvision
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data=torchvision.datasets.MNIST(
    train=True,
    transform=transform,
    download=True,
    root="./data",
)

test_data=torchvision.datasets.MNIST(
    train=False,
    transform=transform,
    root="./data",
)



