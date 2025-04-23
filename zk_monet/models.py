import torch
import torch.nn as nn
import torch.nn.functional as F


class MuLayer(nn.Module):
    """
    Implementation of the Mu-Layer, which is the core building block of MONet.
    
    A Mu-Layer computes Y = C[(AX) ⊙ (BDX) + AX] where:
    - X is the input tensor of shape [d, s] (d-dimensional tokens, batch size s)
    - A, B, C, D are learnable parameter matrices
    - ⊙ denotes Hadamard (elementwise) product
    """
    
    def __init__(self, in_dim, out_dim, hidden_dim=None, l_dim=None):
        super(MuLayer, self).__init__()
        
        if hidden_dim is None:
            hidden_dim = max(in_dim, out_dim)
        
        if l_dim is None:
            l_dim = hidden_dim
            
        self.A = nn.Parameter(torch.randn(hidden_dim, in_dim) * 0.02)
        self.B = nn.Parameter(torch.randn(hidden_dim, l_dim) * 0.02)
        self.C = nn.Parameter(torch.randn(out_dim, hidden_dim) * 0.02)
        self.D = nn.Parameter(torch.randn(l_dim, in_dim) * 0.02)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [d, s]
        
        Returns:
            Output tensor of shape [o, s]
        """
        # z1 = AX
        z1 = torch.matmul(self.A, x)
        
        # z2 = BX
        z2 = torch.matmul(self.B, torch.matmul(self.D, x))
        
        # z4 = z1 ⊙ z2
        z4 = z1 * z2
        
        # z5 = z4 + z1
        z5 = z4 + z1
        
        # Y = Cz5
        y = torch.matmul(self.C, z5)
        
        return y


class LayerNorm(nn.Module):
    """
    Simple Layer Normalization implementation
    """
    def __init__(self, dim):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-5
    
    def forward(self, x):
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + self.eps
        normalized = (x - mean) / std
        return self.weight.unsqueeze(1) * normalized + self.bias.unsqueeze(1)


class PolyBlock(nn.Module):
    """
    A Poly-Block consists of two Mu-Layers with a layer normalization operation
    between them and a shortcut connection.
    """
    
    def __init__(self, dim, hidden_dim=None):
        super(PolyBlock, self).__init__()
        
        if hidden_dim is None:
            hidden_dim = dim * 2
            
        self.mu_layer1 = MuLayer(dim, dim, hidden_dim)
        self.layer_norm = LayerNorm(dim)
        self.mu_layer2 = MuLayer(dim, dim, hidden_dim)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [d, s]
        
        Returns:
            Output tensor of shape [d, s]
        """
        # First Mu-Layer
        z = self.mu_layer1(x)
        
        # Layer Normalization
        z = self.layer_norm(z)
        
        # Second Mu-Layer with shortcut connection
        return self.mu_layer2(z) + x


class MONet(nn.Module):
    """
    MONet: Multilinear Operator Network implementation
    
    This model consists of:
    1. An embedding layer
    2. A sequence of Poly-Blocks
    3. A final classification layer
    """
    
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_blocks=3):
        super(MONet, self).__init__()
        
        self.embedding = MuLayer(input_dim, hidden_dim)
        
        # Create a sequence of Poly-Blocks
        self.blocks = nn.ModuleList([
            PolyBlock(hidden_dim) for _ in range(num_blocks)
        ])
        
        self.classifier = MuLayer(hidden_dim, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, input_dim]
        
        Returns:
            Output tensor of shape [batch_size, output_dim]
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        # Now x is [batch_size, input_dim]; transpose to [input_dim, batch_size]
        x = x.t()
        
        # Embedding
        x = self.embedding(x)
        
        # Process through Poly-Blocks
        for block in self.blocks:
            x = block(x)
        
        # Classification layer
        logits = self.classifier(x)
        
        # Transpose back to [batch_size, output_dim]
        return logits.t()


def create_monet_tiny(input_dim, num_classes):
    """
    Creates a tiny MONet model with around 10M parameters
    """
    hidden_dim = 128
    num_blocks = 2
    return MONet(input_dim, num_classes, hidden_dim, num_blocks)


def create_monet_small(input_dim, num_classes):
    """
    Creates a small MONet model with around 30M parameters
    """
    hidden_dim = 256
    num_blocks = 3
    return MONet(input_dim, num_classes, hidden_dim, num_blocks)