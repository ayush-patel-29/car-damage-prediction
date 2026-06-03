from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import torchvision.models as models

class_names = ['F_Breakage', 'F_Crushed', 'F_Normal', 'R_Breakage', 'R_Crushed', 'R_Normal']

trained_model = None

class CarClassifierResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.model = models.resnet50(weights=None)
        # Freezing all the layers except the final fully connected layer
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.layer4.parameters():
            param.requires_grad = True
        
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.model.fc.in_features, num_classes)
        )

    def forward(self, x):
        x = self.model(x)
        return x


def predict(image_path):
    # Load the trained model

    # Define the image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load and preprocess the image
    image = Image.open(image_path).convert("RGB")
    print(transform(image).shape)  # Debugging line to check the shape of the transformed image
    print(transform(image).unsqueeze(0).shape)  # Debugging line to check the transformed image tensor with batch dimension
    image = transform(image).unsqueeze(0)  # Add batch dimension

    global trained_model
    
    if trained_model is None:
        trained_model = CarClassifierResNet(num_classes=len(class_names))
        model_path = Path(__file__).resolve().parent / "model" / "saved_model_2.pth"
        trained_model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        trained_model.eval()
    
    with torch.no_grad():
        outputs = trained_model(image)
        _, predicted = torch.max(outputs, 1)
        return class_names[predicted.item()]
