"""Unit tests for zk_monet/quantization.py (needs torch; tensors kept tiny)."""
import pytest

torch = pytest.importorskip("torch")


# --- QuantizedParameter: affine (asymmetric, unsigned) quantization ---------

def test_8bit_reconstruction_error_within_half_a_step(quantization):
    """Rounding to the nearest level means no value is off by more than scale/2.

    This is the defining accuracy guarantee of uniform quantization; a larger
    error would mean the scale or zero-point is computed wrongly.
    """
    t = torch.randn(64, generator=torch.Generator().manual_seed(0))
    qp = quantization.QuantizedParameter(t, num_bits=8)
    err = (qp.dequantize() - t).abs().max().item()
    assert err <= qp.scale / 2 + 1e-6


def test_4bit_error_is_larger_than_8bit_error(quantization):
    """Fewer bits must give coarser reconstruction on the same tensor."""
    t = torch.randn(64, generator=torch.Generator().manual_seed(1))
    err8 = (quantization.QuantizedParameter(t, 8).dequantize() - t).abs().max().item()
    err4 = (quantization.QuantizedParameter(t, 4).dequantize() - t).abs().max().item()
    assert err4 > err8


def test_quantized_values_stay_in_unsigned_range(quantization):
    """Stored integers must fit in [0, 2**bits - 1] (int32 storage, uint semantics)."""
    t = torch.linspace(-5, 5, 33)
    for bits in (2, 4, 8):
        qp = quantization.QuantizedParameter(t, bits)
        assert qp.quantized.dtype == torch.int32
        assert int(qp.quantized.min()) >= 0
        assert int(qp.quantized.max()) <= 2 ** bits - 1


def test_all_zeros_tensor_reconstructs_exactly(quantization):
    """Zero range takes the scale=1.0 branch; zeros must survive the round trip."""
    qp = quantization.QuantizedParameter(torch.zeros(5), 8)
    assert qp.scale == 1.0
    assert torch.equal(qp.dequantize(), torch.zeros(5))


@pytest.mark.parametrize("value", [3.0, -2.0])
def test_integer_constant_tensor_reconstructs_exactly(quantization, value):
    """With scale fixed at 1.0, small integer constants are represented exactly."""
    qp = quantization.QuantizedParameter(torch.full((4,), value), 8)
    assert torch.allclose(qp.dequantize(), torch.full((4,), value))


@pytest.mark.xfail(strict=True, reason="BUG: constant tensors use scale=1.0, so non-integer "
                   "constants are rounded to an integer (0.5 -> 0.0)")
def test_fractional_constant_tensor_reconstructs_exactly(quantization):
    """A constant tensor carries no range information, but its single value
    should still be recoverable. Currently 0.5 dequantizes to 0.0."""
    qp = quantization.QuantizedParameter(torch.full((4,), 0.5), 8)
    assert torch.allclose(qp.dequantize(), torch.full((4,), 0.5))


@pytest.mark.xfail(strict=True, reason="BUG: constants outside [0, 255] are clamped "
                   "(300.0 -> 255.0) because scale stays 1.0")
def test_large_constant_tensor_reconstructs_exactly(quantization):
    qp = quantization.QuantizedParameter(torch.full((4,), 300.0), 8)
    assert torch.allclose(qp.dequantize(), torch.full((4,), 300.0))


# --- QuantizedModel.optimize_bit_width ---------------------------------------

def _tiny_problem():
    g = torch.Generator().manual_seed(0)
    model = torch.nn.Linear(4, 3)
    with torch.no_grad():
        model.weight.copy_(torch.randn(3, 4, generator=g))
        model.bias.copy_(torch.randn(3, generator=g))
    inputs = torch.randn(32, 4, generator=g)
    labels = model(inputs).argmax(dim=1)  # model is 100% accurate on its own labels
    return model, inputs, labels


def _accuracy(model, inputs, labels):
    with torch.no_grad():
        return (model(inputs).argmax(dim=1) == labels).float().mean().item()


def test_optimize_bit_width_returns_widths_in_search_range(quantization):
    """Every parameter gets a width in [2, num_bits]."""
    model, inputs, labels = _tiny_problem()
    widths = quantization.QuantizedModel(model, num_bits=8).optimize_bit_width(inputs, labels)
    assert set(widths) == {"weight", "bias"}
    assert all(2 <= b <= 8 for b in widths.values())


def test_optimize_bit_width_restores_original_weights(quantization):
    """The search swaps quantized weights in; the model must be left unchanged."""
    model, inputs, labels = _tiny_problem()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    quantization.QuantizedModel(model, 8).optimize_bit_width(inputs, labels)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


@pytest.mark.parametrize("max_error", [0.05, 0.0])
def test_chosen_width_keeps_accuracy_within_max_error(quantization, max_error):
    """Each returned width, applied to its parameter alone, must keep accuracy
    within max_error of the float model — including the strict max_error=0.0."""
    model, inputs, labels = _tiny_problem()
    base = _accuracy(model, inputs, labels)
    widths = quantization.QuantizedModel(model, 8).optimize_bit_width(inputs, labels, max_error=max_error)
    for name, bits in widths.items():
        orig = getattr(model, name).data.clone()
        with torch.no_grad():
            getattr(model, name).data.copy_(quantization.QuantizedParameter(orig, bits).dequantize())
        assert _accuracy(model, inputs, labels) >= base - max_error
        with torch.no_grad():
            getattr(model, name).data.copy_(orig)


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="BUG: _set_param uses getattr(model, name), which fails for nested "
                          "parameter names such as '0.weight' in nn.Sequential")
def test_optimize_bit_width_supports_nested_modules(quantization):
    model = torch.nn.Sequential(torch.nn.Linear(4, 3))
    inputs = torch.randn(8, 4)
    labels = model(inputs).argmax(dim=1)
    quantization.QuantizedModel(model, 8).optimize_bit_width(inputs, labels)


def test_quantize_model_wraps_every_named_parameter(quantization):
    model = torch.nn.Linear(4, 3)
    qm = quantization.quantize_model(model, num_bits=6)
    assert set(qm.quantized_params) == {"weight", "bias"}
    assert qm.num_bits == 6


# --- sign_remainder_grouping ---------------------------------------------------

def test_sign_remainder_grouping_quotient_and_remainder_invariant(quantization):
    """numer = QY * 2**k + R with 0 <= R < 2**k — the identity a verifier checks."""
    qw = torch.tensor([[3, 1, 4], [1, 5, 9]], dtype=torch.int64)
    qx = torch.tensor([2, 6, 5], dtype=torch.int64)
    z_w, z_x, scale, k = 2, 3, 7, 4
    qy, r = quantization.sign_remainder_grouping(qw, qx, z_w, z_x, scale, k)
    h = qw.matmul(qx) - qw.sum(dim=1) * z_x - qx.sum() * z_w
    numer = h * scale
    assert torch.equal(qy * (1 << k) + r, numer)
    assert bool(((r >= 0) & (r < (1 << k))).all())


def test_sign_remainder_grouping_hand_computed_values(quantization):
    """Small case worked by hand: qw=[[1,2]], qx=[3,4], z_w=1, z_x=1, scale=1, k=2.
    G1=11, G2=3, G3=7 -> H=1 -> QY=0, R=1."""
    qy, r = quantization.sign_remainder_grouping(
        torch.tensor([[1, 2]]), torch.tensor([3, 4]), 1, 1, 1, k=2)
    assert qy.tolist() == [0] and r.tolist() == [1]
