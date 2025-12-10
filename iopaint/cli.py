import os
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import typer
from fastapi import FastAPI
from loguru import logger
from typer import Option

from iopaint.const import DEFAULT_MODEL_DIR, MODEL_DIR_HELP, OUTPUT_DIR_HELP, INPUT_HELP, QUALITY_HELP, INBROWSER_HELP
from iopaint.runtime import setup_model_dir, dump_environment_info, check_device
from iopaint.schema import Device

typer_app = typer.Typer(pretty_exceptions_show_locals=False, add_completion=False)


@typer_app.command(help="Download ZITS model")
def download(
    model_dir: Path = Option(
        DEFAULT_MODEL_DIR,
        help=MODEL_DIR_HELP,
        file_okay=False,
        callback=setup_model_dir,
    ),
):
    from iopaint.download import cli_download_model
    cli_download_model("zits")


@typer_app.command(name="list", help="List downloaded models")
def list_model(
    model_dir: Path = Option(
        DEFAULT_MODEL_DIR,
        help=MODEL_DIR_HELP,
        file_okay=False,
        callback=setup_model_dir,
    ),
):
    from iopaint.download import scan_models
    scanned_models = scan_models()
    for it in scanned_models:
        print(it.name)


@typer_app.command(help="Start ZITS inpainting server")
def start(
    host: str = Option("127.0.0.1"),
    port: int = Option(8080),
    inbrowser: bool = Option(False, help=INBROWSER_HELP),
    model_dir: Path = Option(
        DEFAULT_MODEL_DIR,
        help=MODEL_DIR_HELP,
        dir_okay=True,
        file_okay=False,
        callback=setup_model_dir,
    ),
    device: Device = Option(Device.cpu),
    input: Optional[Path] = Option(None, help=INPUT_HELP),
    output_dir: Optional[Path] = Option(None, help=OUTPUT_DIR_HELP, dir_okay=True, file_okay=False),
    quality: int = Option(100, help=QUALITY_HELP),
):
    dump_environment_info()
    device = check_device(device)

    if input and not input.exists():
        logger.error(f"invalid --input: {input} not exists")
        exit(-1)
    if output_dir:
        output_dir = output_dir.expanduser().absolute()
        logger.info(f"Image will be saved to {output_dir}")
        if not output_dir.exists():
            logger.info(f"Create output directory {output_dir}")
            output_dir.mkdir(parents=True)

    model_dir = model_dir.expanduser().absolute()

    from iopaint.download import cli_download_model, scan_models

    scanned_models = scan_models()
    if "zits" not in [it.name for it in scanned_models]:
        logger.info(f"zits not found in {model_dir}, try to downloading")
        cli_download_model("zits")

    from iopaint.api import Api
    from iopaint.schema import ApiConfig

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if inbrowser:
            webbrowser.open(f"http://localhost:{port}", new=0, autoraise=True)
        yield

    app = FastAPI(lifespan=lifespan)

    api_config = ApiConfig(
        host=host,
        port=port,
        model="zits",
        device=device,
        input=input,
        output_dir=output_dir,
        quality=quality,
    )
    print(api_config.model_dump_json(indent=4))
    api = Api(app, api_config)
    api.launch()
