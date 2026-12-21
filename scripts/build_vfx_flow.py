"""Bake original evolving fields into the VFX flipbooks.

Run .venv/Scripts/python scripts/build_vfx_flow.py [flame coil ...] offline.
The gray channel stores unassociated heat, *not* a color or alpha mask.
The camera looks along Z, with X right and Y up. Time is in turns.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from numpy import cos, sin, exp, pi, hypot
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

SIDE = 256
DEST = Path(__file__).resolve().parents[1] / "public/vfx/flow"
tau = 2 * pi
axis = (np.arange(SIDE, dtype=np.float32) + .5) * (2 / SIDE) - 1
x, y = np.meshgrid(axis, -axis)
r, a = hypot(x, y), np.arctan2(y, x)
h = .5 + .5 * y


def sat(v):
    return np.clip(v, 0, 1)


def smooth(lo, hi, v):
    v = sat((v - lo) / (hi - lo))
    return v * v * (3 - 2 * v)


def bell(v, width):
    return exp(-np.square(v / width))


@lru_cache(maxsize=120)
def lattice(seed, period, depth):
    dims = (period, 96) if not depth else (depth, period, 96)
    samples = np.random.default_rng(seed).standard_normal(dims)
    return spline_filter(samples, mode="grid-wrap", output=np.float32)


def noise(seed, u, v, period=96, z=None):
    coords = (v, u) if z is None else (np.broadcast_to(z, u.shape), v, u)
    return map_coordinates(lattice(seed, period, 12 if z is not None else 0),
                           coords, mode="grid-wrap", prefilter=False)


def advect(seed, u, v, time, period, octaves=4, decay=.52):
    """Tile the lattice along the flow. Integer periods close every octave."""
    return sum(decay**k * noise(seed+k, u*2**k, (v-time)*period*2**k, period*2**k)
               for k in range(octaves))


def glow(f, radius):
    return gaussian_filter(f, radius, mode="constant")


def light(energy, broad=.55, tight=.65):
    """Simulate light scattering at two scales without flattening the hot spots."""
    energy = np.maximum(0, energy)
    near = glow(energy, 3)
    fog = glow(energy, 15)
    return sat(.08 + .78*energy + .12*near), sat(energy + tight*near + broad*fog)


def sparks(time, seed, count, spread, length):
    rng = np.random.default_rng(seed)
    dust = np.zeros_like(x)
    for u, v, size, drift in rng.random((count, 4)):
        age = (v+time) % 1
        dx = x - (2*u-1)*spread - .07*sin(age*7+drift*tau)
        dy = y - (age*1.9-.9)
        dust += (sin(age*pi)*bell(dx+dy*.17, .005+size*.009)
                 * bell(dy, length*(.3+drift)))
    return dust


def flame(time):
    # Rising, counter-rotating vortex pairs fold the flame front into lobes.
    # The central fuel jet outruns the cooler, entrained gas on either side.
    u, v = x.copy(), h.copy()
    for i in range(6):
        age = (time + i*.437) % 1
        side = 1 if i % 2 else -1
        cx = side*(.39 + .14*sin(7*age+i))
        dx, dy = (u-cx)*.64, v-age
        twist = (side * 1.72 * sin(pi*age)**1.4
                 * exp(-(dx*dx + dy*dy)/(.010 + age*.012)))
        u, v = cx+(dx*cos(twist)-dy*sin(twist))/.64, age+dx*sin(twist)+dy*cos(twist)
    v *= .91 + .28*abs(u)
    bend = (.09 + .14*h)*advect(5, 1.2*u, v, time, 4, 3)
    bend += .055*advect(11, 6*u, v, time, 6)
    u += bend + .11*sin(10*v-tau*time)*h
    billow = advect(20, 5*u, v, time, 5, 5)
    fine = advect(29, 12*u + .6*billow, v+.069*billow, time, 9)
    fuel = 1.13 - 1.24*h - abs(u)*1.4 - .19*x*x
    fuel += (.093+.13*h)*billow + .066*fine
    fuel -= .99*smooth(.22, .01, h-.13*x*x)
    sheet = smooth(-.13, .13, fuel)
    core = smooth(.16, .65, fuel + .085*fine)
    edge = bell(fuel-.06, .052)*(.53+.47*sat(.5+fine))
    dust = sparks(time, 211, 18, .79, .022)
    heat = .08 + .27*sheet + .60*core + .24*edge + .83*dust
    fog = glow(sheet, 15)
    alpha = (.75*sheet+.36*core+.23*edge + .47*fog + .96*dust
             + .12*bell(fuel+.12, .19)*sat(.5+.34*fine))
    return sat(heat), sat(alpha)*smooth(0, .088, h)*smooth(1, .78, h)


def coil(time):
    # The orbital velocity increases inward. Two flows shear past each other,
    # with the fine threads following a steeper logarithmic spiral.
    p = tau*time
    bend = noise(81, 3*x+.7*cos(p), 3*y+.7*sin(p))
    d = r*(1+.045*bend + .018*noise(82, 7*x+sin(p), 7*y+cos(p)))
    spiral = a + 3.1*np.log(.12+d) - p
    u, v = cos(spiral)*d, sin(spiral)*d
    current = noise(83, 4*u, 4*v) + .46*noise(84, 9*u, 9*v)
    phase = spiral + .21*current
    grain = (noise(85, 22*u, 22*v) + .49*noise(86, 49*u, 49*v)
             + .28*noise(87, 98*u, 98*v))
    plasma = .46 + .31*current + .18*grain
    arms = sin(2*phase + .64*sin(spiral) + .11*grain)
    threads = bell(arms, .113) + .52*bell(arms+.36, .075)
    shear = a + 4.6*np.log(.13+d) - p + .37*sin(3*d+p)
    wisps = noise(88, 8*cos(shear)*d, 8*sin(shear)*d)
    outer = d-.735 + .03*current
    rim = (.97*bell(outer, .017) + .42*bell(outer, .066)
           + .48*bell(outer-.069, .008))*sat(.74+.37*grain+.35*wisps)
    body = (.45*sat(plasma) + .24*sat(wisps) + threads*sat(.47+plasma)
            + .42*bell(sin(3*shear+.24*wisps), .12)*sat(current+.55))
    energy = body*smooth(.07, .53, d)*smooth(.99, .61, d) + rim
    energy += .5*bell(d-.18, .04)*sat(.6+grain*.2+.39*current)
    energy += .8*sat(grain-1.72)*bell(r-.66, .21)
    return light(energy*smooth(.99, .82, r), broad=.43, tight=.41)


def mist(time):
    # Integrate extinction through a rotating volume. Shade toward a high,
    # off-axis light by sampling the density of the neighbouring shadow ray.
    p = tau*time
    alpha, emission = np.zeros_like(x), np.zeros_like(x)
    for z in np.linspace(-.78, .78, 13):
        u = 2.65*x + .69*sin(p + z) + .5*z
        v = 2.65*y + .51*cos(p + z) - .3*z
        w = 2.8*z + .8*cos(1.7*y+p)
        curl = noise(51, u, v, z=w)
        u += .55*curl
        v += .51*noise(53, u, v, z=w+4)
        mass = (noise(55, u, v, z=w) + .55*noise(56, 2*u, 2*v, z=2*w)
                + .29*noise(57, 4*u, 4*v, z=4*w) + .17*noise(58, 8*u, 8*v, z=8*w))
        rho = smooth(-.32, .68, .96 - 2.1*(r*r + z*z) + .49*mass + .15*curl)
        cloud = rho*.26
        shade = .09 + .64*(1-np.roll(rho, (9, 6), (0, 1))) + .13*sat(.5+mass)
        emission = emission*(1-cloud) + shade*cloud
        alpha = alpha*(1-cloud) + cloud
    return sat(emission/np.maximum(alpha, .01)), alpha*smooth(.99, .59, r)


def beam(time):
    pulse = advect(110, x*8, h, time, 4)
    dust = sparks(time, 415, 38, .78, .044)
    u = x + .045*sin(h*10-tau*time) + .019*pulse
    energy = (.78*bell(u, .096)+.42*bell(u, .27)+.15*bell(u, .52))
    energy *= 1+.24*pulse+.24*advect(116, x*27, h, time, 3)
    for j in range(8):
        v = h*7.3 + j*2.39 - tau*time
        ribbon = u - (.22+.041*j)*sin(v) - .04*sin(3*v)
        width = .013+.031*(.5+.5*cos(v))
        energy += (.44+.22*sin(v+1.3))*bell(ribbon, width)
    energy += dust + .22*bell(x, .67)*sat(advect(121, x*58, h, time, 3))
    energy += .86*bell(x, .36)*bell(h-.072, .056)
    heat, alpha = light(.71*energy, .39, .41)
    return heat, alpha*smooth(0, .075, h)*smooth(1, .77, h+.068*abs(x))


def discharge(time, rock=False):
    """Recursively split each leader. Side channels attach to displaced joints."""
    rng = np.random.default_rng(49 if rock else 212)
    p = time*tau
    res = SIDE*4
    ink = Image.new("L", (res, res))
    draw = ImageDraw.Draw(ink)

    def path(start, end, steps, level):
        points = np.array([start, end])
        for k in range(steps):
            n = len(points)-1
            jitter = rng.normal(0, .75, n)
            if not rock:
                jitter += .69*sin(rng.uniform(0, tau, n) + p*(1+k%4))
            jitter *= (.24 if level else .135)
            delta = np.diff(points, axis=0)
            perpendicular = np.stack([delta[:, 1]*2.45, -.41*delta[:, 0]], 1)
            mid = points[:-1]+delta*rng.uniform(.36, .64, (n,1)) + jitter[:,None]*perpendicular
            refined = np.empty((2*n+1, 2))
            refined[::2], refined[1::2] = points, mid
            points = refined
        forks = [10, 5, 0][level]
        for j in range(forks):
            origin = points[rng.integers(1, len(points)-1)]
            dx = rng.uniform(.18, .76) * (-1 if j%2 else 1) * .57**level
            dy = rng.uniform(.02, .53) * (.58 if rock else 1) * .54**level
            path(origin, origin+[dx, dy], steps-2, level+1)
        width = [5.9 if rock else 3.8, 1.49, .79][level]
        phase = rng.uniform(0, tau)
        power = [1, .86, .63][level]
        if not rock:
            power *= .84+.16*sin(p*5+phase) if not level else .56+.44*cos(p*3+phase)
        coords = (points+1)*res/2
        for i, (b, c) in enumerate(zip(coords, coords[1:])):
            fade = 1 - (i/(len(coords)-1))**1.9 if level or rock else 1
            thick = width * (1 + rng.uniform(-.28, .24))
            draw.line([tuple(b), tuple(c)], fill=int(255*power*fade**.43),
                      width=max(1, round(4*thick*fade**.52)))

    path([0, -.99], [0, .98], 7, 0)
    line = np.array(ink.resize((SIDE, SIDE), Image.Resampling.LANCZOS), np.float32)/255
    if rock:
        # Ground fractures point away from the source at the bottom of the tile.
        line = line[::-1]
        line *= .95+.54*cos(h*9-p)+.25*noise(95, x*17, h*84)
    else:
        line *= 1.26+.19*sin(h*8+p*3)
    ember = line + glow(line, 1.4)*.84
    return light(ember, broad=1.95, tight=.97)


def bolt(time):
    return discharge(time)


def crack(time):
    return discharge(time, rock=True)


def comet(time):
    trail = .75-y
    plume = advect(130, x*7, -h, time, 4)
    u = x + .054*trail*plume + .052*sin(8*h+tau*time)*trail
    k = sat(.45+.29*plume+.18*advect(142, u*22, -h, time, 3))
    energy = 1.38*bell(hypot(x, 2.47*trail), .23)
    energy += bell(x, .35)*bell(trail, .19)
    exhaust = (.58+k)*bell(u, .095+.25*h)
    exhaust += .92*bell(u, .028+.05*h)
    for j in range(5):
        q = h*7 + tau*time + j*1.26
        ribbon = .36*sin(j*1.26)*(1-h**5) + .19*sin(q)*(1-h)
        exhaust += .59*bell(u-ribbon, .023)*(.46+k)
    energy += exhaust*smooth(-.061, .08, trail)*h**1.53
    energy += sparks(-time, 34, 19, .71, .022)*h*smooth(.89, .63, h)
    return light(energy)


def wave(time):
    p = tau*time
    wind = noise(151, 4*x+sin(p), 4*y+cos(p))
    dust = noise(152, x*18+sin(p), y*18+cos(p))
    d = r - .79 + .015*wind + .006*dust
    foam = noise(153, 7*x-1.8*cos(p), 7*y+1.8*sin(p))
    energy = (.79+.36*foam)*bell(d, .018) + .39*bell(d, .082)
    energy += .72*bell(d-.055-.012*foam, .007)*sat(.44+.52*wind)
    energy += .41*sat(.44+dust)*bell(d+.07+.025*foam, .032)
    echo = bell(sin(18*d-p*.5+wind*.65), .18)
    energy += .56*echo*sat(foam+.5)*bell(d+.145, .156)
    energy += .27*sat(.45+foam)*bell(d+.14, .132)
    return light(energy)


def blade(time):
    p = tau*time
    s = sat(a/pi+.5)
    tip = smooth(0, .2, s)*smooth(1, .86, s)
    strength = sat(cos(a))**1.23
    d = r-.825
    swipe = advect(162, d*17, s, time, 4)
    width = .013+strength*(.22+.06*swipe)
    ridge = (.79+.46*strength)*bell(d, .009+.024*strength)
    cutting = sat(1+d/np.maximum(width, .014))*smooth(.018, -.01, d)
    energy = ridge + cutting*(.37*swipe+.73)
    energy += .55*bell(d+.16*strength+.018*swipe, .013)*sat(.38+swipe)
    energy += .31*bell(d+.11, .17)*sat(.37+swipe)
    energy += .76*bell(d-.046-.019*sin(a*7-p), .007)*sat(.36+.77*sin(a*4-p))
    energy += .48*bell(d+.13, .17)*sat(advect(168, d*81, s, time, 5)-.63)
    return light(energy*tip)


def flare(time):
    p = tau*time
    rng = np.random.default_rng(556)
    energy = 1.7*bell(r, .17) + .43*bell(r, .37)
    for angle, length, phase, strength in rng.random((42, 4)):
        b = a-angle*tau-.086*sin(phase*tau+p)
        power = .41+.56*strength+.25*cos(p+phase*tau)
        spread = .012+.076*strength**4
        ray = bell(sin(b)*r, spread*np.maximum(.04, 1.15-r))
        energy += .95*ray*power*bell(r, .14+.56*length)*(cos(b)>0)
    energy += .86*bell(y, .009)*bell(x, .87) + .58*bell(x, .016)*bell(y, .76)
    energy += .26*bell(r-.42-.09*sin(p), .012)*sat(cos(a*5+p))
    return light(energy, broad=.37, tight=.41)


def ice(time):
    # Interlocking crystal faces refract a travelling specular band.
    p = time*tau
    left = np.interp(h, [0, .16, .32, 1], [0, -.49, -.445, .02])
    right = np.interp(h, [0, .24, .47, 1], [0, .51, .365, .02])
    ridge = np.interp(h, [0, .39, 1], [0, -.092, .02])
    edge = np.maximum(left-x, x-right)
    face = np.where(x < ridge, h+.61*x, h-.31*x)
    reflect = np.maximum(.0, cos(face*14-p*2))**13
    veins = noise(184, x*12+h*9, h*28)
    seam = h-.35-.47*x
    body = (.17+.36*(x<ridge)+.12*(seam<0)+.15*cos(face*12+2)+.4*reflect)
    body += .26*sat(veins)*bell(h-.24, .27) + .57*bell(seam, .008)
    energy = body*smooth(.01, -.01, edge) + .88*bell(edge, .023)
    energy += .68*bell(x-ridge, .018)+.27*bell(edge+.054, .018)
    energy += .71*bell(edge, .09)*reflect + sparks(time, 33, 12, .71, .013)*.85
    return light(energy, .45, .26)


def streak(time):
    # A small core sits inside overlapping volumes of forward and wide scatter.
    # Vary the density along the tangent instead of translating the sprite.
    t = tau*time
    head = .21 + .095*sin(t)
    u = y-head
    energy = 1.06*bell(x, .092)*bell(u, .33)
    energy += .56*bell(x, .135)*bell(u+.22, .53)
    energy += .31*bell(x, .28)*bell(u, .44)
    energy += .16*bell(x, .63)*bell(u+.14, .61)
    energy *= .88 + .19*cos(y*5.7-t)
    return light(energy, .63, .22)


def build(name, field):
    atlas = Image.new("LA", (SIDE*4, SIDE*4))
    # Guard texels keep linear filtering inside a tile on every edge.
    edge = smooth(.986, .88, np.maximum(abs(x), abs(y)))
    for i in range(16):
        heat, alpha = field(i/16)
        alpha = np.rint(255*sat(alpha)*edge)
        heat = np.where(alpha > 0, np.rint(255*sat(heat)), 0)
        tile = Image.fromarray(np.stack([heat, alpha], -1).astype(np.uint8))
        atlas.paste(tile, (i%4*SIDE, i//4*SIDE))
    path = DEST / (name+".png")
    atlas.save(path)
    print(name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    fields = {f.__name__: f for f in (flame, coil, beam, mist, bolt, crack,
                                      comet, wave, blade, flare, ice, streak)}
    DEST.mkdir(exist_ok=True, parents=True)
    for name in sys.argv[1:] or fields:
        build(name, fields[name])
