extends SceneTree

# Args: request.json result.json. Poses each package in a rotated, scaled holder and records
# hull points and current LOD triangles in the asset's own frame (glTF world).

func _initialize():
    call_deferred("_run")

func _vec(v) -> Array:
    return [v.x, v.y, v.z]

func _points(asset: Node3D, node: Node3D, points) -> Array:
    var to_asset := asset.global_transform.affine_inverse() * node.global_transform
    var out := []
    for p in points:
        out.append(_vec(to_asset * p))
    return out

func _snapshot(asset: Node3D, names: Array) -> Dictionary:
    var parts := {}
    for i in asset.parts.size():
        var part: MeshInstance3D = asset.parts[i]
        var body: CollisionObject3D = null
        for child in part.get_children():
            if child is CollisionObject3D:
                body = child
        var shape: CollisionShape3D = body.get_child(0)
        parts[names[i]] = {
            "parent": "" if part.get_parent() == asset else str(part.get_parent().name),
            "body": body.get_class(),
            "lod": asset.levels[asset.active_lod][i] == part.mesh,
            "hull": _points(asset, shape, shape.shape.points),
            "faces": _points(asset, part, _corners(part.mesh)),
        }
    return parts

# Triangle corners of the surfaces actually rendered.
func _corners(mesh: Mesh) -> PackedVector3Array:
    var out := PackedVector3Array()
    for s in mesh.get_surface_count():
        var arrays := mesh.surface_get_arrays(s)
        var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
        if arrays[Mesh.ARRAY_INDEX] == null:
            out.append_array(vertices)
        else:
            for i in arrays[Mesh.ARRAY_INDEX]:
                out.append(vertices[i])
    return out

func _joint(info: Dictionary) -> Dictionary:
    var out := {}
    for key in info:
        var v = info[key]
        out[key] = _vec(v) if v is Vector3 else [v.x, v.y] if v is Vector2 else v
    return out

func _drag(start: Vector2, offset: Vector2):
    var press := InputEventMouseButton.new()
    press.button_index = MOUSE_BUTTON_LEFT
    press.pressed = true
    press.button_mask = MOUSE_BUTTON_MASK_LEFT
    press.position = start
    press.global_position = start
    root.push_input(press)
    var move := InputEventMouseMotion.new()
    move.button_mask = MOUSE_BUTTON_MASK_LEFT
    move.position = start + offset
    move.global_position = start + offset
    move.relative = offset
    root.push_input(move)
    var release := press.duplicate()
    release.pressed = false
    release.button_mask = 0
    release.position = start + offset
    release.global_position = start + offset
    root.push_input(release)

func _run():
    var args := OS.get_cmdline_user_args()
    var request = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
    if not request is Dictionary:
        push_error("Pass absolute paths: Godot runs from the project folder")
        quit(1)
        return
    var result := {"version": Engine.get_version_info().string, "packages": {}}
    for package in request.packages:
        var holder := Node3D.new()
        holder.transform = Transform3D(Basis.from_euler(Vector3(0.3, 1.1, -0.2)).scaled(Vector3.ONE * 1.5), Vector3(3, -1, 2))
        root.add_child(holder)
        var asset: Node3D = load("res://%s/asset.tscn" % package).instantiate()
        holder.add_child(asset)
        asset.automatic_lod = false
        var names: Array = request.names[package]
        var out := {"names": Array(asset.get_joint_names()), "joints": {}, "poses": []}
        for joint in asset.get_joint_names():
            out.joints[joint] = _joint(asset.get_joint(joint))
        for pose in request.poses:
            asset.reset_joints()
            var applied := {}
            for joint in pose.values:
                applied[joint] = [asset.set_joint(joint, pose.values[joint]), asset.get_joint(joint).value]
            asset.set_lod(int(pose.lod))
            out.poses.append({"name": pose.name, "applied": applied, "parts": _snapshot(asset, names)})
        result.packages[package] = out
        holder.free()
    var demo: Node3D = load("res://%s/main.tscn" % request.packages[0]).instantiate()
    root.add_child(demo)
    await process_frame
    await process_frame
    var slider: HSlider = demo.sliders[request.slider]
    var yaw: float = demo.yaw
    _drag(slider.get_global_rect().get_center(), Vector2(40, 0))
    var dragged := {"sliders": demo.sliders.keys(), "yawAfterSlider": demo.yaw - yaw,
        "slider": slider.value, "joint": demo.asset.get_joint(request.slider).value}
    _drag(Vector2(root.size) - Vector2(60, 60), Vector2(40, 0))
    dragged.yawAfterOrbit = demo.yaw - yaw
    result.demo = dragged
    var file := FileAccess.open(args[1], FileAccess.WRITE)
    file.store_string(JSON.stringify(result))
    file.close()
    print("JOINT_PROBE_OK ", result.version)
    quit(0)
