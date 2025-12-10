import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "1"
os.environ["LRU_CACHE_CAPACITY"] = "1"
os.environ["TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT"] = "1"

import warnings
warnings.simplefilter("ignore", UserWarning)


def entry_point():
    from iopaint.cli import typer_app
    typer_app()
