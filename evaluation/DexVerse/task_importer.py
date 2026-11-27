"""Load the installed SDK's registration helper without registering its demos.

The standalone upstream importer uses only Python's standard library. Loading
that file directly preserves its behavior without importing isaaclab_tasks'
unrelated RL environments and their optional agent dependencies.
"""
import importlib.util
from pathlib import Path

source = Path('/path/to/private-resource')
spec = importlib.util.spec_from_file_location('_dexverse_sdk_importer', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import_packages = module.import_packages
