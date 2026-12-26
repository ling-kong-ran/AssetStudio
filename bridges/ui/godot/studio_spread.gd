@tool
class_name StudioSpread
extends BoxContainer
## A row or column that puts the space its children leave free between them.


func _notification(what: int) -> void:
	if what == NOTIFICATION_SORT_CHILDREN:
		_spread()


## The container has put them beside each other already.
func _spread() -> void:
	var shown := get_children().filter(func(one: Node) -> bool: return one is Control and one.visible and not one.top_level)
	if shown.size() < 2:
		return
	var axis := 1 if vertical else 0
	var last: Control = shown.back()
	var backwards := not vertical and is_layout_rtl()
	var free := maxf(0, last.position.x if backwards else size[axis] - last.position[axis] - last.size[axis])
	for i in shown.size():
		shown[i].position[axis] += (-free if backwards else free) * i / (shown.size() - 1)
