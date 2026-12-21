"""Rasterize 24-unit vector icon paths to portable, transparent PNG assets."""
from io import BytesIO
from math import atan2, ceil, cos, pi, sin, sqrt, tau
import re

from PIL import Image, ImageChops, ImageDraw

from .store import Problem


def _arc(start, end, rx, ry, degrees, large, sweep):
    if not rx or not ry or start == end:
        return [end]
    rad = degrees*pi/180
    c, s = cos(rad), sin(rad)
    dx, dy = [(a-b)*.5 for a,b in zip(start,end)]
    x, y = c*dx+s*dy, -s*dx+c*dy
    factor = max(1, sqrt((x/rx)**2 + (y/ry)**2))
    rx, ry = abs(rx)*factor, abs(ry)*factor
    d = (x/rx)**2 + (y/ry)**2
    k = (-1 if large == sweep else 1)*sqrt(max(0,1/d-1))
    cx, cy = k*rx*y/ry, -k*ry*x/rx
    a = atan2((y-cy)/ry,(x-cx)/rx)
    b = atan2((-y-cy)/ry,(-x-cx)/rx)
    span = (b-a) % tau if sweep else -((a-b) % tau)
    count = max(2, ceil(abs(span)*10))
    samples = []
    for j in range(1,count+1):
        angle = a+span*j/count
        xx, yy = cx+rx*cos(angle), cy+ry*sin(angle)
        samples.append((c*xx-s*yy + start[0]-dx, s*xx+c*yy + start[1]-dy))
    return samples


def _contours(path):
    tokens = re.findall(r"[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?", path)
    if len(tokens) > 8192:
        raise ValueError("too many segments")
    x = y = 0
    points = []
    i, cmd = 0, ""
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        c = cmd.upper()
        if c == "Z":
            if points:
                x, y = points[0]
                yield points
            points, cmd = [], ""
            continue
        size = {"M":2,"L":2,"H":1,"V":1,"C":6,"Q":4,"A":7}[c]
        args = list(map(float,tokens[i:i+size]))
        i += size
        if len(args) != size or any(abs(v)>1e5 for v in args):
            raise ValueError("invalid coordinates")
        dx,dy = (x,y) if cmd.islower() else (0,0)
        if c == "H":
            end = args[0]+dx,y
        elif c == "V":
            end = x,args[0]+dy
        else:
            end = args[-2]+dx,args[-1]+dy
        if c == "M":
            if points:
                yield points
            points = []
            cmd = "l" if cmd.islower() else "L"
        if c == "A":
            points.extend(_arc((x,y),end,*args[:5]))
        elif c in ("C","Q"):
            control = [(x,y)] + [(a+dx,b+dy) for a,b in zip(args[::2],args[1::2])]
            for j in range(1,17):
                curve = control
                while len(curve)>1:
                    curve = [tuple(v+(w-v)*j/16 for v,w in zip(a,b)) for a,b in zip(curve,curve[1:])]
                points.append(curve[0])
        else:
            points.append(end)
        x,y = end
    if points:
        yield points


def png(image):
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def icon(path, color):
    mask = Image.new("1", (192,192))
    try:
        for poly in _contours(path):
            if len(poly) < 3:
                continue
            segment = Image.new("1", mask.size)
            ImageDraw.Draw(segment).polygon([(x*8,y*8) for x,y in poly], fill=1)
            mask = ImageChops.logical_xor(mask,segment)
    except (KeyError,ValueError,OverflowError,ZeroDivisionError) as exc:
        raise Problem(422, "图标路径无效，请使用 M/L/H/V/C/Q/A/Z 矢量指令") from exc
    img = Image.new("RGBA", mask.size, color)
    img.putalpha(ImageChops.multiply(mask.convert("L"),img.getchannel("A")))
    return png(img.resize((96,96),Image.Resampling.LANCZOS))


def wheel(count,active,inner,outer,size,palette):
    scale = 768 / max(size,1)
    image = Image.new("RGBA",(768,768))
    draw = ImageDraw.Draw(image)
    normal, edge, hot, accent = palette
    for i in range(count):
        mid = -pi/2 + tau*i/count
        angles = [mid + (j/32 - .5)*(tau/count-.04) for j in range(33)]
        points = [(384+cos(a)*r*scale,384+sin(a)*r*scale)
                  for r,seq in [(outer,angles),(inner,reversed(angles))] for a in seq]
        draw.polygon(points, fill=hot if i==active else normal,
                     outline=accent if i==active else edge, width=max(1,round(scale*(2 if i==active else 1))))
    r = max(0,(inner-4)*scale)
    draw.ellipse((384-r,384-r,384+r,384+r), fill=normal,outline=edge,width=2)
    return png(image)
