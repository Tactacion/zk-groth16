import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
import random


def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_cifar10(batch_size=64, num_workers=2):
    """Load CIFAR-10 dataset"""
    # Data transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Load training set
    trainset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=True,
        download=True, 
        transform=transform
    )
    trainloader = DataLoader(
        trainset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=num_workers
    )
    
    # Load test set
    testset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=False,
        download=True, 
        transform=transform
    )
    testloader = DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers
    )
    
    # Define classes
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck')
    
    return trainloader, testloader, classes


def create_small_dataset(dataset, num_samples, seed=42):
    """Create a small subset of a dataset for quick testing"""
    set_seed(seed)
    indices = torch.randperm(len(dataset))[:num_samples]
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=1, shuffle=False)


def visualize_results(results_dict, save_path=None):
    """Visualize benchmark results"""
    metrics = [
        'constraint_count', 'proving_time', 'verification_time', 'proof_size'
    ]
    
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    axs = axs.ravel()
    
    for i, metric in enumerate(metrics):
        ax = axs[i]
        
        # Extract values for all models
        models = []
        values = []
        
        for model_name, results in results_dict.items():
            value = results['average'].get(metric)
            if value is not None:
                models.append(model_name)
                values.append(value)
        
        # Create bar chart
        ax.bar(models, values)
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_ylabel(metric.split('_')[0].title())
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on top of bars
        for j, v in enumerate(values):
            if metric == 'constraint_count':
                label = f"{v/1e6:.2f}M"
            elif metric == 'proof_size':
                label = f"{v/1024:.2f}KB"
            elif metric.endswith('_time'):
                label = f"{v:.3f}s"
            else:
                label = f"{v}"
            
            ax.text(j, v*1.02, label, ha='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        
    plt.show()