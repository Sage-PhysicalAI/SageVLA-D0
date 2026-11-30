import argparse
import importlib.metadata
import json
import platform
import sys

from _bootstrap import EXPERIENCES, ROOT, SKILL


def main():
    parser = argparse.ArgumentParser(description="Report interpreter and optional backend packages.")
    parser.parse_args()
    packages = {}
    for name in ("PyYAML", "numpy", "torch", "triton", "tilelang"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    print(json.dumps({"python": sys.executable, "platform": platform.platform(),
                      "toolkit_root": str(ROOT), "skill": str(SKILL),
                      "experiences": str(EXPERIENCES), "packages": packages,
                      "gpu_validation": "not_run", "validated_gpu_operators": []}, indent=2))


if __name__ == "__main__":
    main()
