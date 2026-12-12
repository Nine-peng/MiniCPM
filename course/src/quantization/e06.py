"""A's E06 loading gate; C calls this after loading, outside measurement.

This checks configuration scope and actual loader evidence, not batch execution
or the complete M3 record contract. No model or GPU dependencies are imported.
"""
from .e01 import validate_e01_loading


def validate_e06_loading(config, metadata):
    expected = {"phase": "M3", "experiment_id": "E06", "precision": "nf4",
                "use_cache": True, "batch_size": 2, "order": "original"}
    for key, value in expected.items():
        if type(config.get(key)) is not type(value) or config[key] != value:
            raise ValueError(f"E06 loading evidence: unexpected {key}")
    # Reuse the unchanged runtime module/storage/cache checks on a local view.
    # The real config and its execution provenance remain M3/E06, unmodified.
    view = dict(config, phase="M2", experiment_id="E01")
    return dict(validate_e01_loading(view, metadata), phase="M3", experiment_id="E06")
