import os
# Enable PySNARK detailed logging for verification timing
os.environ["PYSNARK_LOG"] = "1"
import time
import torch
import numpy as np
from pysnark.runtime import snark, PrivVal as Var
from collections import defaultdict
from tqdm import tqdm

from zk_monet.quantization import quantize_model
from zk_monet.r1cs_generator import generate_r1cs_constraints

@snark
def verify_monet_inference(model_params, input_data):
    outputs, _ = generate_r1cs_constraints(model_params, input_data,
                                           optimize=True)
    return [out.value for out in outputs]

def time_execution(func, *args, **kwargs):
    start = time.time()
    result = func(*args, **kwargs)
    return result, time.time() - start

def benchmark_model(model, dataset_loader,
                    num_samples=10,
                    backend="snarkjs",
                    input_scale=1<<16,
                    debug=False,
                    slice_n=None):
    """
    Benchmark MONet end-to-end with optional debug:
      1) PyTorch inference
      2) R1CS build (original and optimized)
      3) Proof+verify (skipped if debug)
      4) Metrics collection
    """
    os.environ["PYSNARK_BACKEND"] = backend

    # 1) Gather samples
    all_samples = []
    for imgs, labels in dataset_loader:
        for i in range(imgs.size(0)):
            all_samples.append((imgs[i].numpy(), int(labels[i].item())))
        if len(all_samples) >= num_samples:
            break
    all_samples = all_samples[:num_samples]

    # 2) Quantize model once
    quantized = quantize_model(model, None, num_bits=8)
    flat_q = {name: qp.quantized.numpy()
              for name, qp in quantized.quantized_params.items()}

    # 3) Build hierarchical dict
    emb = {k: flat_q[f"embedding.{k}"] for k in ("A","B","C","D")}
    blocks = []
    for i in range(len(model.blocks)):
        ml1 = {k: flat_q[f"blocks.{i}.mu_layer1.{k}"] for k in ("A","B","C","D")}
        ln  = {
            "weight": flat_q[f"blocks.{i}.layer_norm.weight"],
            "bias":   flat_q[f"blocks.{i}.layer_norm.bias"]
        }
        ml2 = {k: flat_q[f"blocks.{i}.mu_layer2.{k}"] for k in ("A","B","C","D")}
        blocks.append({"mu_layer1": ml1, "layer_norm": ln, "mu_layer2": ml2})
    cls = {k: flat_q[f"classifier.{k}"] for k in ("A","B","C","D")}
    model_params = {"embedding": emb, "blocks": blocks, "classifier": cls}

    results = defaultdict(list)

    for idx, (inp_arr, _) in enumerate(tqdm(all_samples, desc="Samples"), start=1):
        print(f"\nSample {idx}/{len(all_samples)}:")

        # 1) Inference
        inp_t = torch.tensor(inp_arr, dtype=torch.float32).view(1, -1)
        print("  [1/4] Inference…", end="")
        _, t_inf = time_execution(lambda: model(inp_t))
        results['inference_time'].append(t_inf)
        print(f" {t_inf:.3f}s")

        # 2) R1CS generation: original vs optimized
        print("  [2/4] R1CS gen…", end="")
        flat_in = [int(round(v * input_scale)) for v in inp_arr.flatten()]
        # original constraints (no optimize)
        _, stats_orig = generate_r1cs_constraints(model_params, flat_in,
                                                  optimize=False,
                                                  slice_n=slice_n)
        # optimized constraints
        _, stats_opt = generate_r1cs_constraints(model_params, flat_in,
                                                 optimize=True,
                                                 slice_n=slice_n)
        results['r1cs_generation_time'].append(stats_opt['generation_time'])
        results['constraint_orig'].append(stats_orig['constraint_count'])
        results['constraint_opt'].append(stats_opt['constraint_count'])
        results['variable_count'].append(stats_opt['variable_count'])
        print(f" {stats_opt['generation_time']:.3f}s, {stats_orig['constraint_count']}↦{stats_opt['constraint_count']} cnsts")

        # 3) Proof + verify (skip if debug)
        if debug:
            print("  [3/4] Prove & verify… SKIPPED in debug")
            results['proving_time'].append(0.0)
            results['verification_time'].append(0.0)
            results['proof_size'].append(0)
        else:
            print("  [3/4] Prove & verify…", end="", flush=True)
            start = time.time()
            _ = verify_monet_inference(model_params, flat_in)
            t_proof = time.time() - start
            results['proving_time'].append(t_proof)
            print(f" {t_proof:.3f}s")

            # capture verification time
            vt = None
            try:
                # opt: read pysnark_log in a with-block - it is opened once per sample and was never closed explicitly
                with open("pysnark_log") as log_file:
                    log = log_file.read()
                if "Verification time:" in log:
                    vt = float(log.split("Verification time:")[1].split()[0])
            except FileNotFoundError:
                pass
            results['verification_time'].append(vt)

                        # In Groth16, proof size is constant: 192 bits
            results['proof_size'].append(192)  # bits

    # 4) Averages
    avg = {}
    for k, vals in results.items():
        clean = [v for v in vals if v is not None]
        avg[k] = float(sum(clean)/len(clean)) if clean else None

    return {'detailed': results, 'average': avg}


def compare_models(results_dict):
    """
    Build a text table comparing average metrics for each model.
    """
    metrics = [
        'inference_time', 'r1cs_generation_time',
        'proving_time', 'verification_time',
        'constraint_orig', 'constraint_opt', 'proof_size'
    ]
    table = "Model Comparison:\n" + "-"*80 + "\n"
    header = "Model".ljust(20) + "".join(m.replace('_',' ').title().ljust(15) for m in metrics) + "\n"
    table += header + "-"*80 + "\n"

    for name, res in results_dict.items():
        row = name.ljust(20)
        for m in metrics:
            v = res['average'].get(m)
            if v is None:
                fmt = "N/A"
            elif m in ('constraint_orig', 'constraint_opt'):
                fmt = f"{int(v)}"
            elif m == 'proof_size':
                fmt = f"{v/1024:.2f}KB" if v else "N/A"
            elif m.endswith('_time'):
                fmt = f"{v:.3f}s"
            else:
                fmt = str(v)
            row += fmt.ljust(15)
        table += row + "\n"
    table += "-"*80 + "\n"
    return table
