import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr
import json

# --------------------------
# CNN Architecture (same as training)
# --------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# --------------------------
# Load Model
# --------------------------
model = SimpleCNN(num_classes=10)
model.load_state_dict(torch.load("simple_cnn.pth", map_location="cpu"))
model.eval()

# Load class labels
with open("classes.json", "r") as f:
    classes = json.load(f)

# --------------------------
# Image Preprocessing
# --------------------------
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --------------------------
# Predict Function
# --------------------------
def predict(image):
    image = image.convert("RGB")
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

# --------------------------
# Gradio Interface
# --------------------------
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=gr.Label(label="Predicted Class"),
    title="Simple CNN Classifier (CIFAR-10)",
    description="Upload an image to classify using a small CNN trained on CIFAR-10.",
)

interface.launch()