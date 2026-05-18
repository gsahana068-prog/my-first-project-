# my-first-project-
import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
import zipfile
import os

# Unzip the dataset if it hasn't been unzipped already
zip_file_path = '/content/LungCACXR.png.zip'
extraction_path = 'data/lung'

if not os.path.exists(extraction_path):
    os.makedirs(extraction_path)

with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extraction_path)

# The zip file contains a folder named 'LungCT', which contains 'train' and 'val'
# We need to adjust the root path to point to 'data/lung/LungCT'
extraction_path_adjusted = os.path.join(extraction_path, 'LungCT')

batch_size=32
image_size=224

train_transforms=transforms.Compose([transforms.Resize((image_size,image_size)),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomRotation(10),transforms.ToTensor(),
                                     transforms.Normalize(mean=[0.485,0.456,0.406],
                                                          std=[0.229,0.224,0.225])
])

val_transforms=transforms.Compose([
    transforms.Resize((image_size,
                      image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])

train_dataset= datasets.ImageFolder(root=os.path.join(extraction_path_adjusted, 'train'),transform=train_transforms)
val_dataset= datasets.ImageFolder(root=os.path.join(extraction_path_adjusted, 'val'),transform=val_transforms)
train_loader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True,num_workers=4)
val_loader=DataLoader(val_dataset,batch_size=batch_size,shuffle=False,num_workers=4)

train_dataloader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
val_dataloader=DataLoader(val_dataset,batch_size=batch_size,shuffle=False)