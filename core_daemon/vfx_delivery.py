"""An effect as a file: its receipt and the check before a cloud unlock is committed."""

import hashlib
import json

from .i18n import tr
from .store import Problem
from .vfx import item


def digest(spec):
    body = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def verify(spec, expected=None):
    """The spec itself, untouched, when it is a complete effect and matches its receipt."""
    if expected is not None and expected != digest(spec):
        raise Problem(422, tr("特效源文件和收据不一致，请重新下载或联系发布者。"), code="VFX_DIGEST")
    item.source(spec)
    return spec
