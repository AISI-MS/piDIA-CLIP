"""Use the schema and vocabulary checks from this checkout's cache builder."""
from pathlib import Path
import sys

# The cache builder is also a standalone CLI with sibling-module imports.
CACHE_BUILD_DIR = Path(__file__).resolve().parents[1] / "preprocess" / "cache-build"
sys.path.insert(0, str(CACHE_BUILD_DIR))
try:
    import raw_support
    import raw_support_schema
    import validation
    for module in (raw_support, raw_support_schema, validation):
        if Path(module.__file__).resolve().parent != CACHE_BUILD_DIR:
            raise ImportError(f"Wrong cache builder module: {module.__file__}")
finally:
    sys.path.pop(0)

SPLIT_SALT = raw_support.SPLIT_SALT
contract_from_args = raw_support.contract_from_args
