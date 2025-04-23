import os
# Enable PySNARK detailed logging for verification timing
os.environ["PYSNARK_LOG"] = "1"
import sys
import time
import json
import argparse
import torch
import numpy as np
from pathlib import Path

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from zk_monet.models import create_monet_tiny, create_monet_small
from zk_monet.benchmark import benchmark_model, compare_models
from experiments.utils import set_seed, load_cifar10, create_small_dataset, visualize_results

def parse_args():
    parser = argparse.ArgumentParser(description='ZK-MONet Benchmarking')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for data loaders')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of samples to benchmark')
    parser.add_argument('--backend', type=str, default='snarkjs',
                        choices=['libsnarkgg', 'qaptools', 'snarkjs'],
                        help='PySNARK backend')
    parser.add_argument('--output_dir', type=str, default='results', help='Where to save JSON and plots')
    parser.add_argument('--visualize', action='store_true', help='Save & show bar charts at the end')
    parser.add_argument('--models', nargs='+', default=['tiny', 'small'],
                        choices=['tiny', 'small','lenet','vgg11','vgg16'], help='Which MONet variants to run')
    parser.add_argument('--debug', action='store_true',
                        help='Use tiny 4×4 slices for R1CS and skip proof (super-fast)')
    parser.add_argument('--slice', type=int, default=None,
                        help='If set, use only the first N×N entries of each weight matrix (for mid‑sized circuits)')
    return parser.parse_args()

def prepare_model(model_type, input_dim, num_classes):
    if model_type == 'tiny':
        return create_monet_tiny(input_dim, num_classes)
    elif model_type == 'small':
        return create_monet_small(input_dim, num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def main(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    trainloader, testloader, classes = load_cifar10(batch_size=args.batch_size)
    small_testset = create_small_dataset(testloader.dataset, args.num_samples)

    input_dim = 3 * 32 * 32
    num_classes = 10

    results = {}
    for model_type in args.models:
        print(f"\n{'-'*40}")
        print(f"Benchmarking {model_type.upper()} model")
        print(f"{'-'*40}")

        model = prepare_model(model_type, input_dim, num_classes)
        print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

        benchmark_results = benchmark_model(
            model,
            small_testset,
            num_samples=args.num_samples,
            backend=args.backend,
            input_scale=1<<16,
            debug=args.debug,
            slice_n=getattr(args, 'slice', None)
        )

        model_name = f"ZK-MONet-{model_type.capitalize()}"
        results[model_name] = benchmark_results

        # ——— Fixed Average Printing ———
        print("\nAverage Benchmark Results:")
        avg = benchmark_results['average']

        # Inference time
        it = avg.get('inference_time')
        print(f"inference_time: {it:.3f}s" if it is not None else "inference_time: N/A")

        # R1CS generation time
        rt = avg.get('r1cs_generation_time')
        print(f"r1cs_generation_time: {rt:.3f}s" if rt is not None else "r1cs_generation_time: N/A")

        # Constraint counts (opt vs orig)
        co = avg.get('constraint_orig')
        cc = avg.get('constraint_opt')
        if co is not None and cc is not None:
            red = (co - cc) / co * 100
            print(f"constraint_count: {cc} constraints (opt), down from {co}, {red:.1f}% reduction")
        elif cc is not None:
            print(f"constraint_count: {cc} constraints")
        else:
            print("constraint_count: N/A")

        # Variable count
        vc = avg.get('variable_count')
        print(f"variable_count: {int(vc)}" if vc is not None else "variable_count: N/A")

        # Proving time
        pt = avg.get('proving_time')
        print(f"proving_time: {pt:.3f}s" if pt is not None else "proving_time: N/A")

        # Verification time
        vt = None
        # try multiple log filenames
        for fname in ("pysnark_log", "pysnark.log"):  
            if os.path.isfile(fname):
                with open(fname) as f:
                    for line in f:
                        if line.startswith("Verification time:"):
                            # e.g. "Verification time: 0.012345s"
                            parts = line.split()
                            vt = float(parts[2].rstrip('s'))
                            break
            if vt is not None:
                break
        print(f"verification_time: {vt:.3f}s" if vt is not None else "verification_time: N/A")

        # Proof size (Groth16 default)
        print("proof_size: 192 bits")
        # ————————————————

    comparison = compare_models(results)
    print("\n" + comparison)

    # save JSON + table
    with open(Path(args.output_dir)/'benchmark_results.json', 'w') as f:
        json.dump({k:{'detailed':v['detailed'],'average':v['average']} for k,v in results.items()}, f, indent=2)
    with open(Path(args.output_dir)/'model_comparison.txt', 'w') as f:
        f.write(comparison)

    if args.visualize:
        visualize_results(results, save_path=Path(args.output_dir)/'benchmark_chart.png')

if __name__ == "__main__":
    args = parse_args()
    main(args)
