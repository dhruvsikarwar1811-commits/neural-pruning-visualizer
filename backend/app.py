from flask import Flask, jsonify, request
from flask_cors import CORS
import torch
import torchvision
import torchvision.transforms as transforms
from model import SimpleCNN, apply_pruning, get_model_size, measure_inference_time, evaluate_model, get_weight_heatmap

app = Flask(__name__)
CORS(app)

# Global variables
base_model = None
test_loader = None

def load_data():
    global test_loader
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    test_set = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False)

def init_model():
    global base_model
    base_model = SimpleCNN()
    # Train briefly or load random weights for demo
    print("Model initialized!")

@app.route('/api/init', methods=['GET'])
def initialize():
    load_data()
    init_model()
    size_info = get_model_size(base_model)
    inf_time = measure_inference_time(base_model)
    accuracy = evaluate_model(base_model, test_loader)
    return jsonify({
        "status": "ready",
        "base_accuracy": accuracy,
        "base_inference_ms": inf_time,
        "total_params": size_info["total_params"],
        "nonzero_params": size_info["nonzero_params"]
    })

@app.route('/api/prune', methods=['POST'])
def prune():
    data = request.json
    amount = float(data.get('amount', 0.3))
    pruned = apply_pruning(base_model, amount)
    size_info = get_model_size(pruned)
    inf_time = measure_inference_time(pruned)
    accuracy = evaluate_model(pruned, test_loader)
    sparsity = round(size_info["zero_params"] / size_info["total_params"] * 100, 2)
    return jsonify({
        "pruning_amount": amount,
        "accuracy": accuracy,
        "inference_ms": inf_time,
        "sparsity_percent": sparsity,
        "nonzero_params": size_info["nonzero_params"],
        "total_params": size_info["total_params"]
    })

@app.route('/api/heatmap', methods=['POST'])
def heatmap():
    data = request.json
    amount = float(data.get('amount', 0.0))
    layer = data.get('layer', 'fc1')
    if amount > 0:
        model = apply_pruning(base_model, amount)
    else:
        model = base_model
    weights = get_weight_heatmap(model, layer)
    return jsonify({"layer": layer, "weights": weights})

if __name__ == '__main__':
    print("Starting Neural Pruning Visualizer API...")
    load_data()
    init_model()
    app.run(debug=True, port=5000)
