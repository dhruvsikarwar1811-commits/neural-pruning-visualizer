# 🧠 Neural Network Pruning Visualizer

An interactive web dashboard to visualize how **weight pruning** affects neural network accuracy, inference speed, and model size — built with React + Flask + PyTorch.

## ✨ Features
- Real-time pruning visualization (0% to 90%)
- Accuracy vs Pruning line chart
- Inference Time vs Pruning bar chart
- Live model stats (parameters, sparsity)
- MNIST CNN with L1 Unstructured Pruning

## 🛠️ Tech Stack
| Layer | Technology |
|-------|-----------|
| Frontend | React, Recharts, Axios |
| Backend | Python, Flask, PyTorch |
| Model | CNN on MNIST, L1 Pruning |

## ⚡ Quick Start

### Backend
```bash
conda activate pruning-viz
python backend/app.py
