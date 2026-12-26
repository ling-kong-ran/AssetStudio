class_name StudioCell
extends MarginContainer
## A cell of a grid whose content fills it only up to a limit. In the grid itself, such a limit would be that of the whole column.


func _ready() -> void:
	var content: CanvasItem = get_child(0)
	var follow := func() -> void: visible = content.visible
	content.visibility_changed.connect(follow)
	follow.call()
