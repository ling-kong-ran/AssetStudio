extends SceneTree

func _initialize():
    call_deferred("_run")

func _visible_instances(fx) -> int:
    var total := 0
    for i in fx.batches.size():
        if fx.batches[i].visible:
            total += fx.batches[i].multimesh.visible_instance_count
    return total

func _visible_parts(fx) -> int:
    var total := 0
    for part in fx._parts:
        if part.visible:
            total += 1
    return total

func _probe_surface(packed: PackedScene, rig: Skeleton3D, socket: Node3D) -> void:
    var a = packed.instantiate()
    var b = packed.instantiate()
    a.auto_play = false
    b.auto_play = false
    assert(a.attach_to(rig, "Hand"))
    assert(b.attach_to(rig, "Socket"))
    assert(a.get_parent() is BoneAttachment3D and a.get_parent().bone_idx == 0)
    assert(not a.attach_to(rig, "Missing"))
    a.play(42)
    b.play()
    assert(a.playing and b.playing)
    a.tint = Color(0.2, 0.8, 1.0, 0.75)
    a.intensity = 0.6
    a.duration = 2.0
    a.seek_frame(0)
    var ev := int(a.DATA.event)
    if ev > 0:
        a.trigger_hit()
        assert(a.frame >= float(ev))
    else:
        a.trigger_hit()
    var check_f := maxi(0, ev)
    a.set_quality("high")
    a.seek_frame(check_f)
    var high_vis := _visible_parts(a)
    a.set_quality("medium")
    var med_vis := _visible_parts(a)
    a.set_quality("low")
    var low_vis := _visible_parts(a)
    assert(1 <= low_vis and low_vis <= med_vis and med_vis <= high_vis)
    for part in a._parts:
        if part.visible:
            var mat := part.material_override as ShaderMaterial
            assert(is_equal_approx(float(mat.get_shader_parameter("marchSteps")), 14.0))
    # Soft cancel fades out and locks future layers; hard cancel hides immediately.
    a.set_quality(a.QUALITY_HIGH)
    a.play()
    a.cancel_fade_duration = 0.2
    a.cancel(false)
    a._process(0.1)
    assert(a.playing)
    a._process(0.15)
    assert(not a.playing and _visible_parts(a) == 0)
    # Pool reuse cycle: clean defaults, zero leak.
    a.tint = Color(1.0, 0.0, 0.0, 0.5)
    a.intensity = 0.25
    a.speed = 2.5
    a.set_quality(a.QUALITY_LOW)
    a.reset_for_pool()
    assert(not a.playing and a.frame == 0.0 and _visible_parts(a) == 0)
    assert(a.tint == Color.WHITE and is_equal_approx(a.speed, 1.0) and a.quality == a.QUALITY_HIGH)
    a.play()
    a.seek_frame(check_f)
    assert(a.playing and _visible_parts(a) >= 1)
    a.stop()
    assert(not a.playing and _visible_parts(a) == 0)
    a.free()
    b.free()

func _run():
    var rig := Skeleton3D.new()
    root.add_child(rig)
    rig.add_bone("Hand")
    var socket := Node3D.new()
    socket.name = "Socket"
    rig.add_child(socket)
    for path in OS.get_cmdline_user_args():
        var packed: PackedScene = load(path)
        var probe = packed.instantiate()
        var is_surface: bool = "DATA" in probe
        probe.free()
        if is_surface:
            _probe_surface(packed, rig, socket)
            continue
        var a = packed.instantiate()
        var b = packed.instantiate()
        a.scene_contacts = false
        b.scene_contacts = false
        a.auto_play = false
        a.trigger()
        assert(a.attach_to(rig, "Hand"))
        assert(b.attach_to(rig, "Socket"))
        assert(a.get_parent() is BoneAttachment3D and a.get_parent().bone_idx == 0)
        assert(not a.attach_to(rig, "Missing"))
        assert(not b.attach_to(b.batches[0]))
        rig.set_bone_pose_position(0, Vector3(1.0, 2.0, 3.0))
        socket.position = Vector3.RIGHT
        await process_frame
        await process_frame
        assert(a.global_position.is_equal_approx(Vector3(1.0, 2.0, 3.0)))
        assert(b.global_position.is_equal_approx(Vector3.RIGHT))
        assert(a.playing and a.frame > 0)
        a.tint = Color(0.0, 1.0, 0.0, 0.5)
        a.intensity = 0.5
        a.duration = 4.0
        a.trigger()
        b.play()
        a._process(0.5)
        b._process(0.5)
        var expected_a := (float(a.CLIP.frames) / 4.0) * 0.5
        assert(is_equal_approx(a.frame, expected_a) and is_equal_approx(b.frame, 15.0))
        a.duration = 2.0
        a._process(0.25)
        var expected_a2 := expected_a + (float(a.CLIP.frames) / 2.0) * 0.25
        assert(is_equal_approx(a.frame, expected_a2))
        var tiled := false
        for index in a.batches.size():
            var mat: ShaderMaterial = a.batches[index].multimesh.mesh.material
            var other: ShaderMaterial = b.batches[index].multimesh.mesh.material
            assert(mat != other and mat.get_shader_parameter("tex") == other.get_shader_parameter("tex"))
            var color: Color = mat.get_shader_parameter("color")
            var other_color: Color = other.get_shader_parameter("color")
            assert(color.r == 0 and other_color.r > 0)
            assert(is_equal_approx(color.a, other_color.a * 0.25))
            if a.CLIP.layers[index].has("cells"):
                tiled = true
                a.seek_frame(15)
                assert(mat.get_shader_parameter("tile").is_equal_approx(other.get_shader_parameter("tile")))
                a.seek_frame(0)
                assert(not mat.get_shader_parameter("tile").is_equal_approx(other.get_shader_parameter("tile")))
                a.seek_frame(15)
        assert(tiled == (a.CLIP.get("surface", "") == "flow"))
        a.trigger()
        assert(a.frame == 0 and b.frame == 15 and a.impact_age < 0)
        # B3 gameplay API checks: quality LOD trimming, trigger_hit, cancel, stop, reset_for_pool.
        a.seek_frame(10)
        a.set_quality("high")
        var high_inst := _visible_instances(a)
        a.set_quality("medium")
        var med_inst := _visible_instances(a)
        a.set_quality("low")
        var low_inst := _visible_instances(a)
        assert(low_inst <= med_inst and med_inst <= high_inst)
        a.set_quality(a.QUALITY_HIGH)
        a.trigger_hit(Vector3(0.5, 0.0, 0.0), Vector3.UP, true)
        assert(a.impact_age >= 0.0)
        a.cancel_fade_duration = 0.2
        a.cancel(false)
        a._process(0.1)
        assert(a.get_cancel_alpha() > 0.0 and a.get_cancel_alpha() < 1.0)
        a._process(0.15)
        assert(not a.playing and a.is_stopped())
        for index in a.batches.size():
            assert(not a.batches[index].visible)
        a.reset_for_pool()
        assert(not a.playing and a.frame == 0.0 and a.impact_age < 0.0 and a.tint == Color.WHITE and a.quality == a.QUALITY_HIGH)
        a.play(7)
        assert(a.playing and a.frame == 0.0)
        assert(a.attach_to(socket) and a.attach_to(rig, "Hand"))
        assert(rig.get_child_count() == 2)
        a.free()
        b.free()
    print("VFX_RUNTIME_OK ", Engine.get_version_info().string)
    quit(0)
