"""How large a picture may be, for everything that reads one: a reference, a texture, a component sheet."""

from io import BytesIO

from PIL import Image

from .const import const
from .i18n import tr

# Direct3D, Vulkan and WebGL hold no larger texture on a desktop graphics card, so no engine and no viewer can show one.
MAX_TEXTURE_SIDE = const("format.texture_side")
# Pillow takes twice this many pixels for a decompression bomb and refuses the picture before it decodes anything.
Image.MAX_IMAGE_PIXELS = MAX_TEXTURE_SIDE ** 2 // 2


def open_texture(data, formats=None) -> Image.Image:
    """A picture inside a model, not decoded yet."""
    picture = Image.open(BytesIO(data), formats=formats)
    if max(picture.size) > MAX_TEXTURE_SIDE:
        raise ValueError(tr("模型里有一张 {width}×{height} 的贴图，显卡和游戏引擎最多支持边长 {limit} 像素，请先缩小这张贴图。",
                            width=picture.width, height=picture.height, limit=MAX_TEXTURE_SIDE))
    return picture
