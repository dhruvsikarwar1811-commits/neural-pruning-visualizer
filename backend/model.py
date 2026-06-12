import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms as transforms
import numpy as np
import time

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

def get_model_size(model):
    total = sum(p.numel() for p in model.parameters())
    zeros = sum((p == 0).sum().item() for p in model.parameters())
    return {"total_params": total, "zero_params": zeros, "nonzero_params": total - zeros}

def apply_pruning(model, amount):
    model_copy = SimpleCNN()
    model_copy.load_state_dict(model.state_dict())
    for name, module in model_copy.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
    return model_copy

def measure_inference_time(model, device='cpu'):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28).to(device)
    times = []
    with torch.no_grad():
        for _ in range(50):
            start = time.time()
            model(dummy)
            times.append((time.time() - start) * 1000)
    return round(np.mean(times[10:]), 3)

def evaluate_model(model, test_loader, device='cpu'):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels.to(device)).sum().item()
    return round(100 * correct / total, 2)

def get_weight_heatmap(model, layer_name):
    for name, module in model.named_modules():
        if name == layer_name and hasattr(module, 'weight'):
            w = module.weight.data.cpu().numpy()
            w_flat = w.reshape(w.shape[0], -1)
            return w_flat.tolist()
    return []
