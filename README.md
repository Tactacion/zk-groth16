# ZK-Groth16

Benchmark code for ZK-MONet: a MONet image classifier (a polynomial network built from Mu-Layers - matrix products and one elementwise product, no activation functions) is defined in PyTorch, its weights are quantized to 8 bits, and its forward pass is rebuilt as an arithmetic circuit through PySNARK. `experiments/cifar10_test.py` runs that on CIFAR-10 test images and records timings and constraint tallies.

![Overview: cifar10_test.py passes CIFAR-10 test images and a randomly initialised MONet to the benchmark loop, which quantizes the weights, has the generator rebuild the forward pass as a PySNARK circuit while it tallies constraints, and hands the metrics back to be written to results/](docs/figures/overview.svg)

*Figure 1 - what one benchmark run touches. `cifar10_test.py` picks the test images and creates the model, then `benchmark_model` quantizes the weights once and calls the generator for every sample.*

## Setup & Run

```
pip install -r requirements.txt
python experiments/cifar10_test.py --models tiny --num_samples 1 --slice 4
```

Output goes to `results/benchmark_results.json` and `results/model_comparison.txt`.

Estimates only, no PySNARK needed:

```
python standalone_monet.py
```

Prints a comparison table, saves `benchmark_results.png` and shows the chart (`plt.show()`).

PySNARK smoke test, one small circuit (`x*x + 3*y + 7`):

```
python quick_test.py
```

Without `--slice` the generator loops over every weight in Python. The first layer alone has three 3072 x 3072 matrices (28.3M weights) and the circuit is built three times per sample, so start small.

- run everything from the repo root - `./data`, `results/` and `pysnark_log` are relative paths
- `--slice N` uses only the first N x N entries of every weight matrix
- `--models tiny small` picks the sizes (default both). The parser also lists `lenet`, `vgg11` and `vgg16`, which `prepare_model` does not build
- `--num_samples` is the number of test images per model (default 5)
- `--debug` skips the prove step, `--visualize` saves bar charts to `results/benchmark_chart.png`
- `--backend` is `snarkjs` (default), `libsnarkgg` or `qaptools`
- also there: `--seed` (42), `--batch_size` (64), `--output_dir` (`results`)

The commands are read off `requirements.txt` and the scripts' argument parsers and `__main__` blocks. They were not re-run for this write-up.

## How It Works

### Model

`zk_monet/models.py`:

- `MuLayer` - `Y = C[(AX) * (BDX) + AX]` with `*` the elementwise product. Four weight matrices, no bias, initialised with `randn * 0.02`
- `PolyBlock` - `MuLayer -> LayerNorm -> MuLayer`, plus a shortcut from the block input
- `MONet` - embedding `MuLayer` -> `num_blocks` PolyBlocks -> classifier `MuLayer`. Images are flattened to 3 x 32 x 32 = 3072 values first
- `create_monet_tiny` - hidden size 128, 2 blocks. `create_monet_small` - hidden size 256, 3 blocks

With 3072 inputs and 10 classes the shapes add up to 29,411,072 parameters for tiny and 33,230,848 for small. Most of that is the embedding layer. Its hidden size defaults to `max(in_dim, out_dim)` = 3072, so `A`, `B` and `D` are 3072 x 3072 each.

### Quantization

`quantize_model` in `zk_monet/quantization.py` turns every parameter tensor into 8-bit codes with its own `scale` and `zero_point`: `q = clamp(round(x / scale + zero_point), 0, 255)`, stored as int32. Only the codes go on to the circuit.

### Circuit

`generate_r1cs_constraints` in `zk_monet/r1cs_generator.py` walks the same structure as the PyTorch model (embedding, each PolyBlock, classifier) with PySNARK values in place of tensors. Pixels are normalised to [-1, 1], scaled by 2^16 and rounded to integers. The weight codes go in as plain integer constants.

![One Mu-Layer as the circuit generator builds it: x goes through z1 = A x and z2 = B (D x), the two are multiplied elementwise, z1 is added back and C maps the result to the output, with the amount each step adds to the tally for 4 x 4 matrices](docs/figures/how-it-works.svg)

*Figure 2 - one Mu-Layer in the circuit. `z4 = z1 * z2` is the only step that multiplies two circuit values, every other multiply is by a constant weight.*

The LayerNorm in the circuit is `weight * x + bias` per element (no mean or variance), and the shortcut is one add per element.

### Constraint Tally

While it builds the circuit the generator keeps its own `constraint_count`: +1 for every multiply by a weight, +1 for every add, +1 for every elementwise product. For N x N matrices that is 8N^2 + 2N per Mu-Layer.

With `optimize=True` the same circuit is built and the count is divided afterwards (the code comment calls these estimated reductions): by 2.5 and then 1.75 per Mu-Layer, and each PolyBlock's sum by 3.0 on top. `standalone_monet.py` names the three factors sign-bit grouping, remainder-based verification and stranded encoding.

Worked through by hand for `--models tiny --slice 4`:

| part | counted | with `optimize=True` |
| --- | --- | --- |
| embedding Mu-Layer | 136 | 30 |
| PolyBlock 1 (Mu-Layer 136, LayerNorm 8, Mu-Layer 136, shortcut 4) | 284 | 24 |
| PolyBlock 2 | 284 | 24 |
| classifier Mu-Layer | 136 | 30 |
| total | 840 | 108 |

### Benchmark Loop

`benchmark_model` in `zk_monet/benchmark.py` does this per sample:

- times one PyTorch forward pass - `inference_time`
- runs the generator twice, `optimize=False` and `optimize=True` - `constraint_orig`, `constraint_opt`, `variable_count`, `r1cs_generation_time`
- unless `--debug`, calls `verify_monet_inference` (the generator once more, under PySNARK's `@snark`) and records the wall time - `proving_time`
- looks for a `Verification time:` line in a `pysnark_log` file - `verification_time`
- appends the constant 192 - `proof_size`

It averages each metric at the end, and `cifar10_test.py` writes the JSON and the text table.

### Standalone Estimate

`standalone_monet.py` is a single-file copy of the model with no PySNARK and no circuit. `constraint_count` is 4 x parameters divided by the three factors above, `proving_time` is 10 s per million constraints and `verification_time` is the constant 0.1 s. Of the numbers it charts only `inference_time` is measured. Its tiny and small are smaller than the package's (hidden size 64 with 2 blocks, 128 with 3 blocks). At the end it prints the table again with a `CNN-ZKP` baseline row whose numbers are hardcoded in `main()`.

## What's In The Repo

- `zk_monet/` - the package: `models.py`, `quantization.py`, `r1cs_generator.py`, `stranded_encoding.py`, `benchmark.py`
- `experiments/cifar10_test.py` - the benchmark CLI. `experiments/utils.py` has the seeding, CIFAR-10 loading and plotting helpers
- `experiments/compare.py` - prints a markdown table from two benchmark JSON files
- `standalone_monet.py` - the estimate script, writes `benchmark_results.png`
- `quick_test.py`, `test_import.py` - PySNARK smoke test and an import check for `zk_monet`
- `results/` - `benchmark_results.json` and `model_comparison.txt` in the format `cifar10_test.py` writes (see Example)
- `data/cifar-10-batches-py/` - the CIFAR-10 python batches, about 31 MB each. `load_cifar10` points torchvision at `./data`
- `circuit.r1cs`, `witness.wtns` - a binary R1CS circuit file and a witness file. No script in the repo reads them
- `zk_monet.egg-info/` - setuptools output

## Example

`results/benchmark_results.json` holds one sample of `ZK-MONet-Tiny`:

| metric | value |
| --- | --- |
| `inference_time` | 0.017 s |
| `r1cs_generation_time` | 0.006 s |
| `constraint_orig` / `constraint_opt` | 840 / 108 |
| `variable_count` | 396 |
| `proving_time` | 0.017 s |
| `verification_time` | `null` |
| `proof_size` | 192 |

840 and 108 are the tallies the generator gives for the tiny model at `--slice 4` (table above).

`benchmark_results.png` is the chart `standalone_monet.py` saves:

![Bar charts from standalone_monet.py for ZK-MONet-Tiny and ZK-MONet-Small: estimated constraint count, estimated proving time, constant verification time and measured inference time](benchmark_results.png)

*Figure 3 - `benchmark_results.png` as committed. Only the inference-time panel is measured, the other three come from the formulas under Standalone Estimate.*

## Optimizations Implemented (marked in code with opt: comments)

- `zk_monet/benchmark.py` - `pysnark_log` is read inside a `with` block - it is opened once per sample and was never closed explicitly

## Optimizations Worth Doing Next (not done here)

- `zk_monet/benchmark.py` `benchmark_model()` - the circuit is built three times per sample: twice only to count (`optimize=False`, then `True`) and once more inside `verify_monet_inference`. The two counting passes run the same loops and differ only in the divisions at the end. One pass that returns both numbers would cut a third of the circuit building per sample. Not done because it changes what the generator returns, and every pass also creates PySNARK values, so the circuit PySNARK ends up with would probably change too
- `zk_monet/r1cs_generator.py` `generate_mu_layer_constraints()` - each matrix product is a Python double loop that does `int(A[i, j])`, one PySNARK multiply, one add and three `stats[...] += 1` per weight. One `A[i].tolist()` per row and one multiply per matrix for the tally would give the same numbers with less interpreter work per weight. Same O(rows x cols) and probably small next to the PySNARK calls in the same loop, so it was left alone
- `zk_monet/benchmark.py` `benchmark_model()` - `verify_monet_inference(model_params, flat_in)` gets no `slice_n`. With `--slice N` the embedding there still wraps all 3072 pixels as PySNARK private values and uses only the first N (the weight dicts were already cut to N x N in place by the two counting passes). Passing `flat_in[:slice_n]` would create N private inputs per prove call instead of 3072. Not done because it changes what goes into the proved circuit
- `experiments/utils.py` `load_cifar10()` - also builds the training set and a loader for it, and `cifar10_test.py` only uses `testloader.dataset`. The training set is five batch files of about 31 MB each. Loading just the test split would skip them at start-up. Not done because the function returns `(trainloader, testloader, classes)` and that would have to change

## Issues & Special Notes

- the weights are random (`torch.randn * 0.02`) - there is no training loop or checkpoint in the repo, so the numbers are about circuit size and timing, not accuracy
- `constraint_opt` is an estimate - `optimize=True` builds the same circuit and divides the tally by fixed factors. The code for the techniques (`stranded_encoding.py`, `sign_remainder_grouping()` in `quantization.py`) is separate and the generator does not call it
- the circuit works on the raw 8-bit codes (no `scale` or `zero_point`) and a simplified LayerNorm, so its outputs are not the PyTorch model's outputs. The benchmark does not compare the two
- `proving_time` is the wall time of one `verify_monet_inference` call. Whether the backend proves inside that call is not clear from the code
- `verification_time` is only filled when `pysnark_log` has a `Verification time:` line (`null` in the committed run), and `proof_size` is the constant 192
- `--debug` only skips the prove step - the generator still runs at full size unless `--slice` is set
- `cifar10_test.py` overwrites the two files in `results/` and `standalone_monet.py` overwrites `benchmark_results.png` - all three are committed
- `experiments/compare.py` needs `compare_results/xk/benchmark_results.json` and `compare_results/zkcnn/results.json`, which are not in the repo, and `pandas`, which `requirements.txt` does not list

## Requirements

- Python 3 with `torch>=1.8.0`, `torchvision>=0.9.0`, `numpy>=1.19.0`, `matplotlib>=3.3.0`, `pysnark>=0.3.0`, `tqdm>=4.60.0` (`requirements.txt`)
- `setup.py` lists the same plus `python-libsnark>=0.2.0`. Installing the package is optional - `cifar10_test.py` adds the repo root to `sys.path` itself
- importing anything from `zk_monet`, even just the model, pulls in PySNARK - `zk_monet/__init__.py` imports the generator
- a PySNARK backend. The default is `snarkjs` (`quick_test.py` notes that it invokes snarkjs to prove and verify). The repo does not install or pin it
- no Python version is pinned

Right now this is benchmarking code around a randomly initialised MONet. The circuit is built and tallied for real. The reduced counts, the proof size and the standalone numbers other than inference time come from fixed factors and constants.
