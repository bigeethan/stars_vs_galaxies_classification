import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import tqdm
import torchmetrics

# Create CNN model architecture
class CNNModel(nn.Module):
  def __init__(self, num_classes=2):
    super().__init__()
    
    self.features = nn.Sequential(
      # First group
      nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2),

      # Second group
      nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2),

      # Third group
      nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2)
    )

    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(4 * 4 * 64, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes)
    )
  
  def forward(self, x):
    x = self.features(x)
    x = self.classifier(x)
    return x

transformations = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# Load the stars and galaxies image data
dataset = torchvision.datasets.ImageFolder("data", transform=transformations)

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

# Split the data into 80% training, 20% testing
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNNModel().to(device) # Create model
criterion = nn.CrossEntropyLoss() # Loss function
optimizer = optim.Adam(model.parameters(), lr=0.001) # Set optimizer

num_epochs = 10
best_test_accuracy = 0.0

# Train the model num_epochs times
for epoch in range(num_epochs):
  print(f"Epoch [{epoch + 1}/{num_epochs}]")

  model.train()
  correct, total = 0

  # Train the model on each batch
  for batch_index, (data, targets) in enumerate(tqdm(train_loader)):
    data = data.to(device)
    targets = targets.to(device)
    scores = model(data)
    loss = criterion(scores, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Calculate training accuracy
    _, preds = torch.max(scores, 1)
    correct += (preds == targets).sum().item()
    total += targets.size(0)

  train_accuracy = correct / total
  print(f"Training accuracy: {train_accuracy:.4f}\n")

  correct, total = 0
  model.eval()

  # Calculate test accuracy on each epoch
  with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

  test_accuracy = correct / total
  print(f"Test accuracy: {test_accuracy:.4f}\n")

  # Determine if the model is the most accuracte, save the model if it is
  if test_accuracy > best_test_accuracy:
    best_test_accuracy = test_accuracy

    torch.save(model.state_dict(), "classification.pth")
    print("Saved model")