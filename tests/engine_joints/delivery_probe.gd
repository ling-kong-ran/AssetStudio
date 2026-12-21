extends SceneTree

# Run in a disposable project made by game_bundle.bundle_project. The
# independent render inventory and physics pieces must survive real loading.
var failures := []
var stats := {}

func _initialize():
    call_deferred("_probe")

func _check(ok: bool, message: String):
    if not ok:
        failures.append(message)

func _source(level: int) -> Dictionary:
    var file := FileAccess.open("res://lod%d.glb" % level, FileAccess.READ)
    file.seek(12)
    var size := file.get_32()
    _check(file.get_32() == 0x4e4f534a, "GLB JSON chunk")
    return JSON.parse_string(file.get_buffer(size).get_string_from_utf8())

func _probe():
    var inventory = JSON.parse_string(FileAccess.get_file_as_string("res://colliders.json"))
    var asset = load("res://asset.tscn").instantiate()
    asset.automatic_lod = false
    root.add_child(asset)
    await process_frame
    stats.parts = asset.parts.size()
    stats.colliders = asset.find_children("*", "CollisionShape3D", true, false).size()
    stats.lods = []
    _check(stats.parts == inventory.renderNodes.size(), "visible count")
    _check(stats.colliders == inventory.colliders.size(), "shape count")
    _check(asset.levels.size() == 3, "level count")
    var named := {}
    for i in mini(stats.parts, inventory.renderNodes.size()):
        var meta = inventory.renderNodes[i]
        var mesh: MeshInstance3D = asset.parts[i]
        var p = meta.matrix
        var expected := Vector3(p[12],p[13],p[14])
        named[meta.name] = mesh
        _check(expected.distance_to(mesh.global_position) < .0001, "pivot " + meta.name)
    for level in asset.levels.size():
        asset.set_lod(level)
        var source := _source(level)
        var triangles := 0
        var surfaces := 0
        var materials := 0
        var normal_maps := 0
        var dual_uv := 0
        var custom_materials := 0
        var measured := 0
        for i in asset.parts.size():
            var member = asset.parts[i]
            var mesh: ArrayMesh = member.mesh
            var meta = inventory.renderNodes[i]
            var node = source.nodes[int(meta.lodNodes[level] if meta.has("lodNodes") else meta.nodeIndex)]
            var primitives = source.meshes[int(node.mesh)].primitives
            _check(mesh == asset.levels[level][i], "lod %d part %d" % [level,i])
            for index in mesh.get_surface_count():
                surfaces += 1
                var layout: int = mesh.surface_get_format(index)
                if layout & Mesh.ARRAY_FORMAT_TEX_UV and layout & Mesh.ARRAY_FORMAT_TEX_UV2:
                    dual_uv += 1
                triangles += int(mesh.surface_get_array_index_len(index) / 3.)
                var mat = mesh.surface_get_material(index)
                var binding = source.materials[int(primitives[index].material)]
                var volume: Dictionary = binding.get("extensions", {}).get("KHR_materials_volume", {})
                if volume.has("thicknessTexture"):
                    measured += 1
                    _check(mat is ShaderMaterial, "optical shader lod %d" % level)
                    if mat is ShaderMaterial:
                        var tex = mat.get_shader_parameter("thickness_map")
                        var depth = mat.get_shader_parameter("optical_depth")
                        _check(tex is Texture2D and "texture(thickness_map, UV2).g" in mat.shader.code,
                               "path length texture lod %d" % level)
                        _check(depth != null and is_equal_approx(float(depth), float(volume.thicknessFactor) / float(volume.attenuationDistance)),
                               "optical scale lod %d" % level)
                        if level > 0 and tex is Texture2D:
                            _check(tex.get_width() == 256 and tex.get_height() == 1, "ramp size")
                            _check("thickness_map : filter_linear, repeat_disable" in mat.shader.code, "ramp filtering")
                            _check(mat.get_shader_parameter("ao_strength") == 0., "far AO")
                if mat is StandardMaterial3D:
                    if mat.albedo_texture != null:
                        materials += 1
                    if mat.normal_enabled and mat.normal_texture != null:
                        normal_maps += 1
                elif mat is ShaderMaterial:
                    custom_materials += 1
                    _check(mat.get_shader_parameter("orm_map") != null, "ORM texture %d" % level)
                    var uv := "UV2" if level == 0 else "UV"
                    _check(("texture(orm_map, %s)" % uv) in mat.shader.code and ("texture(normal_map, %s)" % uv) in mat.shader.code,
                           "detail UV sets %d" % level)
                    if mat.get_shader_parameter("base_map") != null:
                        materials += 1
                    if mat.get_shader_parameter("normal_map") != null:
                        normal_maps += 1
        _check(triangles > 0 and surfaces > 0, "empty lod")
        _check(materials == surfaces and normal_maps == surfaces, "materials lod %d" % level)
        # The baked primary mesh uses an atlas on UV1. The distant analytic
        # levels need a second set only for measured optical thickness.
        _check(dual_uv == (surfaces if level == 0 else measured) and custom_materials == dual_uv,
               "atlas UV contract lod %d" % level)
        stats.lods.append({"surfaces":surfaces, "triangles":triangles, "base":materials, "normals":normal_maps,
                           "dualUV":dual_uv, "shader":custom_materials, "thickness":measured})
    stats.joints = 0
    if FileAccess.file_exists("res://joints.json"):
        var records = JSON.parse_string(FileAccess.get_file_as_string("res://joints.json"))
        for record in records.joints:
            var key: String = record.name
            if not named.has(key) or (record.get("parent") and not named.has(record.parent)):
                failures.append("missing " + key)
                continue
            var part: Node3D = named[key]
            var rest := part.global_transform
            if record.get("parent"):
                _check(part.get_parent() == named[record.parent], "parent " + key)
            if record.type != "fixed":
                var limits = record.get("range", [-90,90])
                var endpoint = limits[0] if abs(limits[0]) > abs(limits[1]) else limits[1]
                _check(is_equal_approx(asset.set_joint(key, endpoint), endpoint), "endpoint " + key)
                _check(not part.global_transform.is_equal_approx(rest) or endpoint == 0., "motion " + key)
                asset.reset_joints()
                _check(rest.is_equal_approx(part.global_transform), "return " + key)
            stats.joints += 1
    stats.failures = failures
    print("ASSETSTUDIO_PROBE " + JSON.stringify(stats))
    asset.queue_free()
    await process_frame
    quit(0 if failures.is_empty() else 1)
