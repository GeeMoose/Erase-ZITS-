import os

MPS_UNSUPPORT_MODELS = ["zits"]

DEFAULT_MODEL = "zits"
AVAILABLE_MODELS = ["zits"]

DEFAULT_MODEL_DIR = os.path.abspath(
    os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
)

MODEL_DIR_HELP = f"""
Model download directory (by setting XDG_CACHE_HOME environment variable), by default model download to {DEFAULT_MODEL_DIR}
"""

OUTPUT_DIR_HELP = """
Result images will be saved to output directory automatically.
"""

INPUT_HELP = """
If input is image, it will be loaded by default.
"""

QUALITY_HELP = """
Quality of image encoding, 0-100. Default is 100, higher quality will generate larger file size.
"""

INBROWSER_HELP = "Automatically launch IOPaint in a new tab on the default browser"
