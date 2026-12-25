@tool
class_name StudioHold
extends Node3D
## Stays with a bone of a model, or with any node, `offset` metres along its axes however large the model is drawn. What lies
## below it goes along.

## A model with a skeleton somewhere below it, or any other node.
@export var target: Node3D:
	set(value):
		target = value
		_skeleton = null
		_part = null
		notify_property_list_changed()
## Of the model. Empty: the node itself.
@export var bone := &"":
	set(value):
		bone = value
		_skeleton = null
		_part = null
		_said = false
## Metres.
@export var offset := Vector3.ZERO

var _skeleton: Skeleton3D
var _index := -1
var _part: Node3D
var _said := false


func _process(_delta: float) -> void:
	follow()


## Goes there now. The hold does it by itself every frame.
func follow() -> void:
	if not is_instance_valid(target) or not target.is_inside_tree() or not _found():
		return
	var there := _part.global_transform if _skeleton == null else _skeleton.global_transform * _skeleton.get_bone_global_pose(_index)
	var turn := there.basis.orthonormalized()
	global_transform = Transform3D(turn, there.origin + turn * offset)


func _found() -> bool:
	if is_instance_valid(_skeleton) or is_instance_valid(_part):
		return true
	_skeleton = null
	_part = null
	if bone == &"":
		_part = target
		return true
	for skeleton: Skeleton3D in _skeletons():
		_index = skeleton.find_bone(bone)
		if _index >= 0:
			_skeleton = skeleton
			return true
	_part = target.find_child(String(bone).validate_node_name(), true, false) as Node3D  # a part of a model without bones
	if _part == null and not _said:
		_said = true
		push_error("StudioHold: %s has no bone '%s'" % [target.name, bone])
	return _part != null


func _skeletons() -> Array[Node]:
	var found := target.find_children("*", "Skeleton3D", true, false)
	if target is Skeleton3D:
		found.push_front(target)
	return found


func _validate_property(property: Dictionary) -> void:
	if property.name == &"bone" and is_instance_valid(target):
		var names := PackedStringArray()
		for skeleton: Skeleton3D in _skeletons():
			for i in skeleton.get_bone_count():
				names.append(skeleton.get_bone_name(i))
		property.hint = PROPERTY_HINT_ENUM_SUGGESTION
		property.hint_string = ",".join(names)
