"""Regression coverage for parametric operations in a real Blender interpreter."""

import json
import shutil

import pytest
from places import ROOT

from core_daemon import blender


@pytest.mark.blender
def test_curved_patch_and_slotted_shell(tmp_path):
    scripts = ROOT / "core_daemon/scripts"
    for helper in scripts.glob("studio_*.py"):
        shutil.copyfile(helper, tmp_path / helper.name)
    controls = {}
    (tmp_path / "controls.json").write_text(json.dumps(controls), encoding="utf8")
    script = tmp_path / "check.py"
    script.write_text(
        """import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bmesh
from studio_forms import fair, Part, mat, X, Y, Z, finish, frame

stations=[(0.,.5),(.4,.72),(.8,.72),(1.,.3)]
fine=fair(stations,4)
assert len(fine)==13
for i,(a,b) in enumerate(zip(stations,stations[1:])):
    for row in fine[i*4:i*4+5]:
        for v,low,high in zip(row,a,b):
            assert min(low,high)-1e-7<=v<=max(low,high)+1e-7

base=mat("Base","3d5561",.4,.3)
inside=mat("Inside","cab467",.2,.35)
part=Part("Right",(2,0,0))
profile=[(-1,.5),(1,.5)]
part.shell((2,0,0),Z,profile,.075,base,n=32,inside=inside)
part.slot((2,-.46,0),-Y,Z,1.,.2,.3,material=inside)
part.mirror("Left")
plain=Part("Plain",(4,0,0))
plain.shell((4,0,0),Z,profile,.075,base,n=32,inside=inside)
plate=Part("Plate")
grid=[[(x,.25*x*x,z) for x in (-1.,-.5,0,.5,1.)] for z in (-.5,.5)]
plate.patch(fair(grid,2),.08,base,inside)
array=Part("Multi")
array.box((0,3,0),(1,1,1),base)
array.slot((0,3,.4),Z,X,.5,.12,.4)
array.array(3)
assert len(array.cutters)==3
axis_u,_,axis_w=frame((.22,.31,.92))
center=axis_w*3.42
oblique=Part("Oblique",center)
oblique.shell(center,axis_w,[(-.72,.44),(.72,.52)],.045,base,n=32,inside=inside)
oblique.slot(center+axis_u*.465,axis_u,axis_w,.78,.18,.245,segments=6,material=base)
drill=Part("Drilled",(0,0,3))
drill.box((0,0,3),(1.,1.,.4),base)
drill.bore((0,0,3), Z, .12, .8, material=inside)
joint=Part("Joint",(6,2,0))
joint.box((6,2,0),(2.,.4,.8),base)
coat=mat("Coat","678abc",.28,.31)
tinted=mat("Tint","336687",.12,.18)
cast=mat("Substrate","899099",.67,.55)
dial=Part("Dial",(7,-3,0))
dial.box((7,-3,0),(2,.25,.2),cast,"auto")
dial.cylinder((7,-3,0),Z,.2,.4,coat,24,"auto")
dial.turn((7,-3,.2),Z,[(0,.08),(.04,.08),(.08,.04)],[coat,tinted],16)
dial.box((7.5,-3,.12),(.28,.12,.04),coat)
dial.cylinder((6.5,-3,.12),Z,.06,.04,tinted)
back=Part("Plinth",(0,0,-4))
back.box((0,0,-4),(2.,2.,.6),base)
inset=Part("Badge",(0,0,-3.8))
inset.box((0,0,-3.8),(.63,.78,.2),inside)
beside=Part("Adjacent",(1.5,0,-4))
beside.box((1.5,0,-4),(1.,2.,.6),inside)
objs=finish(texture_size=256)
turned=next(o for o in objs if o.name=="Dial")
assert abs(max(v.co.x for v in turned.data.vertices)-1.)<1e-5
zmax=lambda ob:max(v.co.z+ob.location.z for v in ob.data.vertices)
assert zmax(objs[-2]) > zmax(objs[-3]) + 1e-5
assert abs(zmax(objs[-1])-zmax(objs[-3])) < 1e-6
volumes={}
for obj in objs:
    assert all(m is not None for m in obj.data.materials)
    assert len({m.as_pointer() for m in obj.data.materials}) == len(obj.data.materials)
    if obj.name == "Drilled":
        for f in obj.data.polygons:
            on_wall = abs(f.center.z) < .19 and abs(f.center.x) < .2 and abs(f.center.y) < .2
            assert obj.data.materials[f.material_index] == (inside if on_wall else base)
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    assert len(bm.faces)>0 and all(e.is_manifold for e in bm.edges), obj.name
    assert all(f.calc_area()>1e-10 for f in bm.faces)
    assert obj.data.uv_layers.active
    uv=bm.loops.layers.uv.active
    for face in bm.faces:
        a,b,c=[loop[uv].uv.copy() for loop in face.loops]
        d,e=b-a,c-a
        assert d.x*e.y != d.y*e.x, obj.name
    volumes[obj.name]=bm.calc_volume()
    bm.free()
assert abs(volumes["Left"]-volumes["Right"])<1e-4
assert .89 < volumes["Left"]/volumes["Plain"] < .99
assert .14<volumes["Plate"]<.19
assert 2.8<volumes["Multi"]<3
assert abs(objs[0].location.x-2)<1e-6
ambiguous=Part("Mixed")
ambiguous.shell((0,0,0), Z, profile, .075, base, inside=inside)
ambiguous.bore((0,0,0), X, .1, 2.)
try:
    ambiguous._emit(1,1,43)
except ValueError as exc:
    assert "material=" in str(exc)
else:
    raise AssertionError("a multi-material wall needs an explicit finish")
""",
        encoding="utf8",
    )
    blender.run(script, [], cwd=tmp_path, what="build", timeout=600)
