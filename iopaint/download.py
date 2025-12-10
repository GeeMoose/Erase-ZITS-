import os
from typing import List

from loguru import logger
from pathlib import Path

from iopaint.schema import ModelType, ModelInfo
from iopaint.const import DEFAULT_MODEL_DIR


def cli_download_model(model: str) -> None:
    from iopaint.model import models

    if model in models and models[model].is_erase_model:
        logger.info(f"Downloading {model}...")
        models[model].download()
        logger.info("Done.")
    else:
        logger.error(f"Unknown model: {model}")


def scan_inpaint_models(model_dir: Path) -> List[ModelInfo]:
    res = []
    from iopaint.model import models

    for name, m in models.items():
        if m.is_erase_model and m.is_downloaded():
            res.append(
                ModelInfo(
                    name=name,
                    path=name,
                    model_type=ModelType.INPAINT,
                )
            )
    return res


def scan_models() -> List[ModelInfo]:
    model_dir = os.getenv("XDG_CACHE_HOME", DEFAULT_MODEL_DIR)
    return scan_inpaint_models(model_dir)
