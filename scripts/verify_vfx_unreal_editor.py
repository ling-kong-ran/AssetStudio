"""Editor-side commandlet run by verify_vfx_unreal.py in a fresh project only."""

import json
from math import cos, isclose, radians, sin
from pathlib import Path

import unreal as u


root = Path(__file__).parent
fx = (root / "fx.txt").read_text().strip()
clip = json.loads((root / fx / "motion.json").read_text("utf8"))
assets = u.get_editor_subsystem(u.EditorAssetSubsystem)
actors = u.get_editor_subsystem(u.EditorActorSubsystem)
cls = assets.load_blueprint_class("/Game/AssetStudio/" + fx + "/BP_Effect")


def spawn(actor_class):
    return actors.spawn_actor_from_class(actor_class, u.Vector(0, 0, 0), transient=True)


def close(x, y):
    assert isclose(x, y, abs_tol=0.0001), (x, y)


def batches(actor):
    return sorted(
        actor.get_components_by_class(u.InstancedStaticMeshComponent),
        key=lambda component: component.get_editor_property("translucency_sort_priority"),
    )


def check_rain():
    name = (root / "rain.txt").read_text().strip()
    data = json.loads((root / name / "motion.json").read_text("utf8"))
    rain = spawn(assets.load_blueprint_class("/Game/AssetStudio/" + name + "/BP_Effect"))
    rain.radius = 1.5
    rain.set_actor_location_and_rotation(
        u.Vector(4300, 1200, 1000), u.Rotator(yaw=90), False, True
    )
    # A primitive has immediate query geometry even with asynchronous mesh compilation.
    roof = spawn(u.TriggerBox)
    block = roof.get_component_by_class(u.BoxComponent)
    block.set_mobility(u.ComponentMobility.MOVABLE)
    block.set_box_extent(u.Vector(50, 50, 50))
    block.set_collision_profile_name("BlockAllDynamic")
    roof.set_actor_scale3d(u.Vector(8, 8, 0.2))
    pitch = 12
    # Local +Y points along world -X after the emitter's quarter turn.
    ny, nz = sin(radians(pitch)), cos(radians(pitch))
    cm = 150
    fall, splash = data["layers"]
    rain.trigger()
    drops, rings = batches(rain)

    def place(height):
        roof.set_actor_location_and_rotation(
            u.Vector(4300, 1200, 1000 + height), u.Rotator(pitch=pitch), False, True
        )

    def measure(index, height):
        place(height)
        rain.seek_frame(index)
        active, visible, splashes, clipped = set(), 0, 0, 0
        for i in range(fall["count"]):
            offset = int(rain.frame) * fall["count"] + i
            x, y, z = fall["landing"][offset * 3 : offset * 3 + 3]
            # Solve intersection with the upper cube face independently of engine traces.
            distance = (height * nz + 10) / cm
            t = (ny * (x + 0.17) + nz * 1.75 - distance) / (ny * 0.17 + nz * (1.75 - y))
            hit_y, hit_z = x + 0.17 * (1 - t), 1.75 + t * (y - 1.75)
            for track, batch in ((fall, drops), (splash, rings)):
                sx, sy, sz, angle, width, length = track["samples"][offset * 6 : offset * 6 + 6]
                if width <= 0 or length <= 0:
                    continue
                active.add((x, y, z))
                visible += 1
                transform = batch.get_instance_transform(i, False)
                point = transform.translation
                close(point.x, -z * cm)
                if track is splash:
                    splashes += 1
                    close(point.y, (hit_y + ny * 0.004) * cm)
                    close(point.z, (hit_z + nz * 0.004) * cm)
                    q = transform.rotation
                    close(2 * (q.y * q.z - q.w * q.x), ny)
                    close(1 - 2 * (q.x * q.x + q.y * q.y), nz)
                else:
                    phase = (1.75 + fall["lift"] - sy) / (1.75 - y)
                    close(point.y, (x + 0.17 * (1 - t * phase)) * cm)
                    close(point.z, (1.75 + (hit_z - 1.75) * phase + fall["lift"]) * cm)
                    half = 50 * (
                        transform.scale3d.x * abs(ny * cos(angle) + nz * sin(angle))
                        + transform.scale3d.y * abs(nz * cos(angle) - ny * sin(angle))
                    )
                    assert point.y * ny + point.z * nz - half >= distance * cm - 0.0001
                    clipped += int(transform.scale3d.y < length * rain.radius - 0.0001)
        assert 0 < splashes < visible and len(active) < visible
        assert rain.rain_trace_count == len(active), (rain.rain_trace_count, len(active))
        return dict(frame=rain.frame, roof_cm=height, traces=len(active), visible=visible,
                    splashes=splashes, clipped=clipped)

    samples = [measure(0, 80), measure(17, 155), measure(17, 125), measure(63, 90)]
    assert samples[0]["traces"] < samples[1]["traces"]
    assert sum(row["clipped"] for row in samples) > 0
    # Misses are cached too. Opting out restores authored transforms without a query.
    for enabled, height in ((True, -100), (False, 80)):
        place(height)
        rain.scene_contacts = enabled
        rain.seek_frame(0)
        assert rain.rain_trace_count == (samples[0]["traces"] if enabled else 0)
        for track, batch in ((fall, drops), (splash, rings)):
            for i in range(track["count"]):
                pose = batch.get_instance_transform(i, False)
                close(pose.translation.z, cm * track["samples"][6 * i + 1])
    return samples


first, second = spawn(cls), spawn(cls)
close(first.radius, clip["radius"])
first.tint = u.LinearColor(0.3, 0.7, 0.9, 0.5)
first.intensity, first.speed, first.duration, first.radius = 0.6, 2.0, 3.0, 1.5
first.trigger()
second.trigger()
first.seek_frame(20.0)
assert first.rain_trace_count == second.rain_trace_count == 0
assert first.frame == 20 and second.frame == 0 and first.playing and second.playing
assert len(batches(first)) == len(clip["layers"])
count, depths = 0, []
for track, batch, other in zip(clip["layers"], batches(first), batches(second)):
    assert track["count"] == batch.get_instance_count()
    material = batch.get_material(0)
    assert material != other.get_material(0)
    close(material.get_vector_parameter_value("Tint").r, 0.3)
    close(other.get_material(0).get_vector_parameter_value("Tint").r, 1.0)
    close(material.get_scalar_parameter_value("Opacity"), track["alpha"][20] * 0.3)
    if track.get("cells"):
        close(material.get_scalar_parameter_value("Cell"), track["cells"][20])
    for i in range(track["count"]):
        transform = batch.get_instance_transform(i, False)
        point = transform.translation
        start = 6 * (20 * track["count"] + i)
        x, y, z, angle, w, h = track["samples"][start : start + 6]
        close(point.x, -150 * z)
        close(point.y, 150 * x)
        close(point.z, 150 * y)
        close(transform.scale3d.x, 1.5 * w)
        close(transform.scale3d.y, 1.5 * h)
        depths.append(point.x)
        count += 1
assert max(depths) - min(depths) > 1.0
second.seek_frame(clip["frames"] + 7.0)
first.trigger()
assert first.frame == 0 and second.frame == 7
first.stop()
assert not first.playing and second.playing

# Test a named socket on a temporary copy, leaving /Engine/BasicShapes untouched.
mesh = assets.duplicate_asset("/Engine/BasicShapes/Plane", "/Game/FXProbePlane")
socket = u.new_object(u.StaticMeshSocket, outer=mesh)
socket.set_editor_property("socket_name", "Anchor")
socket.set_editor_property("relative_location", u.Vector(10, 20, 30))
mesh.add_socket(socket)
parent = spawn(u.StaticMeshActor)
component = parent.get_component_by_class(u.StaticMeshComponent)
component.set_mobility(u.ComponentMobility.MOVABLE)
component.set_static_mesh(mesh)
assert not first.attach_and_trigger(component, "WrongName")
assert first.attach_and_trigger(component, "Anchor") and first.playing
assert first.get_attach_parent_actor() == parent
close(first.get_actor_location().z, 30)

# Verify B3 unified gameplay API on AAssetStudioEffect.
first.play()
assert first.playing and first.frame == 0
first.set_quality(u.AssetStudioQuality.LOW)
low_counts = [b.get_instance_count() for b in batches(first)]
first.set_quality(u.AssetStudioQuality.HIGH)
high_counts = [b.get_instance_count() for b in batches(first)]
assert sum(low_counts) <= sum(high_counts)
first.trigger_hit(False, u.Vector(0, 0, 0), u.Vector(0, 0, 1))
first.cancel(True)
assert not first.playing
assert all(not b.is_visible() for b in batches(first))
assert all(not p.is_visible() for p in first.get_components_by_class(u.ProceduralMeshComponent))
first.reset_for_pool()
assert not first.playing and first.frame == 0 and first.quality == u.AssetStudioQuality.HIGH


def check_surface():
    surface_file = root / "surface.txt"
    if not surface_file.is_file():
        return None
    sname = surface_file.read_text().strip()
    sdata = json.loads((root / sname / "motion.json").read_text("utf8"))
    scls = assets.load_blueprint_class("/Game/AssetStudio/" + sname + "/BP_Effect")
    assert scls is not None, "Missing surface BP_Effect"
    actor = spawn(scls)
    actor.play()
    assert actor.playing
    actor.seek_frame(10.0)
    parts = actor.get_components_by_class(u.StaticMeshComponent)
    assert len(parts) == len(sdata["layers"])
    high_vis = sum(1 for p in parts if p.is_visible())
    actor.set_quality(u.AssetStudioQuality.MEDIUM)
    med_vis = sum(1 for p in parts if p.is_visible())
    actor.set_quality(u.AssetStudioQuality.LOW)
    low_vis = sum(1 for p in parts if p.is_visible())
    assert 1 <= low_vis <= med_vis <= high_vis
    actor.set_quality(u.AssetStudioQuality.HIGH)
    actor.seek_frame(2.0)
    actor.trigger_hit(False, u.Vector(0, 0, 0), u.Vector(0, 0, 1))
    assert actor.frame >= sdata["event"]
    actor.cancel(False)
    actor.cancel(True)
    assert not actor.playing and all(not p.is_visible() for p in parts)
    actor.reset_for_pool()
    assert not actor.playing and actor.frame == 0 and actor.quality == u.AssetStudioQuality.HIGH
    niagara = assets.load_asset("/Game/AssetStudio/" + sname + "_Niagara/NS_Effect")
    assert niagara is not None, "Missing surface NS_Effect"
    return dict(layers=len(parts), vis=[low_vis, med_vis, high_vis], niagara=niagara.get_path_name())


report = dict(
    engine=u.SystemLibrary.get_engine_version(),
    layers=len(clip["layers"]),
    checked_instances=count,
    depth_cm=max(depths) - min(depths),
    frames=[first.frame, second.frame],
    socket=str(first.get_attach_parent_socket_name()),
    rain=check_rain(),
    surface=check_surface(),
)
(root / "verified.json").write_text(json.dumps(report, indent=2))
