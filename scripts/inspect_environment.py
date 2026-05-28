#!/usr/bin/env python
"""
E0: Environment Inspection

Checks and records:
    - Python version
    - PyTorch version and CUDA availability
    - GPU info
    - Key package versions
    - Dataset file presence

Output: outputs/stats/environment.json
"""

import json
import os
import sys
import platform
from pathlib import Path
from datetime import datetime


def check_package(name: str) -> str:
    """Try to import a package and return its version."""
    try:
        mod = __import__(name)
        for attr in ["__version__", "version"]:
            ver = getattr(mod, attr, None)
            if ver is not None:
                return str(ver)
        return "installed (no version)"
    except ImportError:
        return "NOT INSTALLED"


def check_file(path: str) -> bool:
    """Check if a file or directory exists."""
    return Path(path).exists()


def main():
    project_root = Path(__file__).resolve().parent.parent

    info = {
        "timestamp": datetime.now().isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "packages": {},
        "cuda": {},
        "datasets": {},
        "directories": {},
    }

    # Core ML packages
    for pkg in [
        "torch", "numpy", "pandas", "scipy", "scikit-learn",
        "matplotlib", "seaborn", "tqdm", "pyyaml", "transformers",
        "datasets", "accelerate", "evaluate", "sentencepiece",
        "peft", "bitsandbytes", "trl",
    ]:
        info["packages"][pkg] = check_package(pkg)

    # CUDA / GPU
    try:
        import torch
        info["cuda"]["torch_version"] = torch.__version__
        info["cuda"]["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda"]["cuda_version"] = torch.version.cuda
            info["cuda"]["gpu_count"] = torch.cuda.device_count()
            info["cuda"]["gpu_names"] = [
                torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())
            ]
            info["cuda"]["gpu_memory_gb"] = [
                round(torch.cuda.get_device_properties(i).total_mem / (1024**3), 1)
                for i in range(torch.cuda.device_count())
            ]
    except Exception as e:
        info["cuda"]["error"] = str(e)

    # Dataset directories
    dataset_dir = project_root / "datasets"
    for ds_name in ["humaid", "crisisbench"]:
        ds_path = dataset_dir / ds_name
        info["datasets"][ds_name] = {
            "exists": ds_path.exists(),
            "path": str(ds_path),
        }

    # Output directories
    output_dir = project_root / "outputs"
    for subdir in ["samples", "stats", "splits", "runs", "tables", "figures", "cases"]:
        info["directories"][subdir] = check_file(output_dir / subdir)

    # Source directories
    src_dir = project_root / "src"
    for subdir in ["datasets", "baselines", "prompts", "optimizers", "evaluation", "utils"]:
        info["directories"][f"src/{subdir}"] = check_file(src_dir / subdir)

    # Write output
    stats_dir = output_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    out_path = stats_dir / "environment.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # Print summary
    print("=" * 60)
    print("  ENVIRONMENT INSPECTION")
    print("=" * 60)
    print(f"  Python:     {info['python_version'].split()[0]}")
    print(f"  PyTorch:    {info['packages'].get('torch', 'N/A')}")
    print(f"  CUDA:       {info['cuda'].get('cuda_available', False)}")
    if info["cuda"].get("cuda_available"):
        for name in info["cuda"].get("gpu_names", []):
            print(f"  GPU:        {name}")
    print(f"  Transformers: {info['packages'].get('transformers', 'N/A')}")
    print(f"  HumAID:     {'OK' if info['datasets']['humaid']['exists'] else 'MISSING'}")
    print(f"  CrisisBench: {'OK' if info['datasets']['crisisbench']['exists'] else 'MISSING'}")
    print(f"\n  Full report: {out_path}")

    # Check for blocking issues
    warnings = []
    if not info["cuda"].get("cuda_available"):
        warnings.append("CUDA NOT available - GPU training will not work")
    if not info["datasets"]["humaid"]["exists"]:
        warnings.append("HumAID dataset not found")
    if not info["datasets"]["crisisbench"]["exists"]:
        warnings.append("CrisisBench dataset not found")

    if warnings:
        print("\n  [WARNINGS]")
        for w in warnings:
            print(f"    - {w}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
