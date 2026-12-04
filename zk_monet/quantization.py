import torch
import numpy as np


class QuantizedParameter:
    """
    Holds quantization parameters and the quantized tensor.
    """
    def __init__(self, tensor: torch.Tensor, num_bits: int = 8):
        qmin, qmax = 0, 2**num_bits - 1
        # Compute min/max once
        min_val = tensor.min().item()
        max_val = tensor.max().item()
        # Scale and zero-point
        scale = (max_val - min_val) / (qmax - qmin) if max_val != min_val else (abs(max_val) or 1.0)
        zero_point = int(round(qmin - min_val / scale))
        zero_point = max(qmin, min(qmax, zero_point))
        self.scale = scale
        self.zero_point = zero_point
        # Quantize in one vectorized op
        q = tensor.div(scale).add(zero_point).round().clamp(qmin, qmax)
        self.quantized = q.to(torch.int32)

    def dequantize(self) -> torch.Tensor:
        return self.quantized.float().sub(self.zero_point).mul(self.scale)


class QuantizedModel:
    """
    Quantizes all parameters of a model and allows quick bit-width tuning.
    """
    def __init__(self, model: torch.nn.Module, num_bits: int = 8):
        self.model = model
        self.num_bits = num_bits
        # Batch quantization: vectorized over parameters dict
        self.quantized_params = {
            name: QuantizedParameter(param.data, num_bits)
            for name, param in model.named_parameters()
        }

    def _set_param(self, name: str, tensor: torch.Tensor):
        # In-place swap on the original model
        with torch.no_grad():
            dict(self.model.named_parameters())[name].data.copy_(tensor)

    def optimize_bit_width(self, inputs: torch.Tensor, labels: torch.Tensor, max_error: float = 0.05):
        """
        Binary-search the minimal bit width for each parameter within [2, num_bits].
        """
        # baseline accuracy
        with torch.no_grad():
            base_out = self.model(inputs)
            base_acc = (base_out.argmax(dim=1) == labels).float().mean().item()

        optimized = {}
        for name, qp in self.quantized_params.items():
            lo, hi = 2, self.num_bits
            best = self.num_bits
            orig_val = dict(self.model.named_parameters())[name].data.clone()
            while lo <= hi:
                mid = (lo + hi) // 2
                test_qp = QuantizedParameter(orig_val, mid)
                self._set_param(name, test_qp.dequantize())
                with torch.no_grad():
                    out = self.model(inputs)
                    acc = (out.argmax(dim=1) == labels).float().mean().item()
                if acc >= base_acc - max_error:
                    best = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            # restore original
            self._set_param(name, orig_val)
            optimized[name] = best
        return optimized


def quantize_model(model: torch.nn.Module, calibration_inputs=None,num_bits: int = 8) -> QuantizedModel:
    return QuantizedModel(model, num_bits)


def sign_remainder_grouping(qw: torch.Tensor, qx: torch.Tensor, z_w: int, z_x: int, scale: float, k: int = 8):
    """
    Inline sign-bit grouping + remainder-based verification with hoisted constants
    and integer operations for speed. Returns (QY, R).

    Args:
        qw: Quantized weight matrix of shape (out_dim, in_dim)
        qx: Quantized input vector of shape (in_dim,)
        z_w: Weight zero-point (scalar)
        z_x: Input zero-point (scalar)
        scale: Integer scaling factor M
        k: Bit precision parameter (default 8)
    """
    # Hoist denom = 2^k
    denom = 1 << k

    # 1) Compute core dot-product
    G1 = qw.matmul(qx)  # shape (out_dim,)

    # 2) Sign-bit terms collapsed with sum reductions
    # G2 = z_x * sum over inputs for each output neuron
    G2 = qw.sum(dim=1).mul(z_x)  # shape (out_dim,)
    # G3 = z_w * sum over weights times inputs (scalar broadcast)
    G3 = qx.sum().mul(z_w)       # scalar

    # 3) Combined H vector
    H = G1.sub(G2).sub(G3)       # shape (out_dim,)

    # 4) Integer division for quotient and remainder
    numer = H.mul(scale)         # shape (out_dim,)
    QY = torch.floor_divide(numer, denom)
    R  = numer.sub(QY.mul(denom))

    return QY, R
