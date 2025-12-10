from enum import Enum
from pathlib import Path
from typing import Optional, Literal, List

from pydantic import BaseModel, Field, computed_field


class ModelType(str, Enum):
    INPAINT = "inpaint"


class ModelInfo(BaseModel):
    name: str
    path: str
    model_type: ModelType
    is_single_file_diffusers: bool = False

    @computed_field
    @property
    def need_prompt(self) -> bool:
        return False

    @computed_field
    @property
    def controlnets(self) -> List[str]:
        return []

    @computed_field
    @property
    def brushnets(self) -> List[str]:
        return []

    @computed_field
    @property
    def support_strength(self) -> bool:
        return False

    @computed_field
    @property
    def support_outpainting(self) -> bool:
        return False

    @computed_field
    @property
    def support_lcm_lora(self) -> bool:
        return False

    @computed_field
    @property
    def support_controlnet(self) -> bool:
        return False

    @computed_field
    @property
    def support_brushnet(self) -> bool:
        return False

    @computed_field
    @property
    def support_powerpaint_v2(self) -> bool:
        return False


class Choices(str, Enum):
    @classmethod
    def values(cls):
        return [member.value for member in cls]


class Device(Choices):
    cpu = "cpu"
    cuda = "cuda"
    mps = "mps"


class HDStrategy(str, Enum):
    ORIGINAL = "Original"
    RESIZE = "Resize"
    CROP = "Crop"


class PluginInfo(BaseModel):
    name: str
    support_gen_image: bool = False
    support_gen_mask: bool = False


class ApiConfig(BaseModel):
    host: str
    port: int
    model: str
    device: Device
    input: Optional[Path] = None
    output_dir: Optional[Path] = None
    quality: int = 100


class InpaintRequest(BaseModel):
    image: Optional[str] = Field(None, description="base64 encoded image")
    mask: Optional[str] = Field(None, description="base64 encoded mask")

    zits_wireframe: bool = Field(True, description="Enable wireframe for zits model.")

    hd_strategy: str = Field(HDStrategy.CROP)
    hd_strategy_crop_trigger_size: int = Field(800)
    hd_strategy_crop_margin: int = Field(128)
    hd_strategy_resize_limit: int = Field(1280)

    sd_keep_unmasked_area: bool = Field(True)


class GenInfoResponse(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""


class ServerConfigResponse(BaseModel):
    plugins: List[PluginInfo] = []
    modelInfos: List[ModelInfo]
    removeBGModel: str = ""
    removeBGModels: List[str] = []
    realesrganModel: str = ""
    realesrganModels: List[str] = []
    interactiveSegModel: str = ""
    interactiveSegModels: List[str] = []
    enableFileManager: bool
    enableAutoSaving: bool
    enableControlnet: bool = False
    controlnetMethod: Optional[str] = None
    disableModelSwitch: bool = True
    isDesktop: bool = False
    samplers: List[str] = []


AdjustMaskOperate = Literal["expand", "shrink", "reverse"]


class AdjustMaskRequest(BaseModel):
    mask: str = Field(..., description="base64 encoded mask")
    operate: AdjustMaskOperate = Field(...)
    kernel_size: int = Field(5)
