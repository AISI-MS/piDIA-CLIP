"""The single model and adapter supported by this inference project."""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from Model import DIAClipV3
from Dataset import RawSupportDataset as DatasetClass

@dataclass(frozen=True)
class ModelRuntime:
    module: str
    model_class: type
    dataset_class: type
    adapter: str

def resolve_runtime(args):
    if args.get_config('Infer', 'model_module') != 'Model':
        raise ValueError('This project supports only its bundled Model')
    if args.get_config('Infer', 'dataset_adapter') != 'Dataset:RawSupportDataset':
        raise ValueError('This checkpoint requires its bundled input adapter')
    if args.get_config('Infer', 'model_class', 'DIAClipV3') != 'DIAClipV3':
        raise ValueError('This project supports only DIAClipV3')
    if args.get_config('Database', 'preprocess_smooth') is not True or args.get_config('Database', 'ppm_smoothing') is not False:
        raise ValueError('Keep trained intensity smoothing and disable legacy PPM smoothing')
    return ModelRuntime('Model', DIAClipV3, DatasetClass, 'Dataset:RawSupportDataset')

def load_checkpoint(model, args):
    """Keep native signature validation and reject partial/nonfinite weights."""
    import hashlib
    with open(args.get_config("Infer","checkpoint_path"),"rb") as handle:
        actual=hashlib.file_digest(handle,"sha256").hexdigest()
    if actual!=args.get_config("Infer","checkpoint_sha256"):raise ValueError("Checkpoint SHA256 mismatch")
    payload = torch.load(args.get_config("Infer", "checkpoint_path"), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must be a state dict or a mapping containing model/state_dict")
    expected = getattr(model, "ARCHITECTURE", None)
    for origin, declared in (("config", args.get_config("Model", "architecture")),
                             ("checkpoint", payload.get("architecture"))):
        if declared is not None and expected is not None and declared != expected:
            raise ValueError(f"{origin} architecture {declared!r} differs from {expected!r}")
    state = payload.get("model", payload.get("state_dict", payload))
    if not isinstance(state, Mapping):
        raise ValueError("Invalid checkpoint state_dict")
    normalized = {key.removeprefix("module."): value for key, value in state.items()}
    if len(normalized) != len(state):
        raise ValueError("Duplicate parameter names after stripping module. prefix")
    for key, value in normalized.items():
        if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")
    model.load_state_dict(normalized, strict=True)
    return model
