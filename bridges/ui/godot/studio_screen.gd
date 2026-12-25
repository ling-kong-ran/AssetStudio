@tool
class_name StudioScreen
extends Control
## A screen that fits its place: its page keeps the proportions it was drawn for and is scaled as a whole.
##
## It works with every stretch setting of a project. Of the sizes the screen was drawn for, it takes the one that is shaped most
## like the place it is in; what is left over goes to the parts that fill.

## Sizes the page is made for, all in the same px.
@export var sizes: Array[Vector2] = []:
	set(value):
		sizes = value
		_fit()
## Off: the page has as many px as the place it is in.
@export var scaled := true:
	set(value):
		scaled = value
		_fit()
## Gets the focus when the screen opens.
@export var first: NodePath
## Languages of the texts. TranslationServer.set_locale("de") changes the language while the game runs.
@export var translations: Array[Translation] = []


func _enter_tree() -> void:
	if not Engine.is_editor_hint():
		for one in translations:
			TranslationServer.add_translation(one)


func _ready() -> void:
	resized.connect(_fit)
	_fit()
	if Engine.is_editor_hint():
		return
	# A second copy of this screen has groups of its own.
	var groups := {}
	for button: BaseButton in find_children("*", "BaseButton", true, false):
		if button.button_group:
			button.button_group = groups.get_or_add(button.button_group, button.button_group.duplicate())
	if not first.is_empty():
		visibility_changed.connect(_open)
		_open()


func _open() -> void:
	if is_visible_in_tree():
		get_node(first).grab_focus.call_deferred()


func _fit() -> void:
	if sizes.is_empty() or not size.x or not size.y or not get_child_count() or not get_child(0) is Control:
		return
	var best := sizes[0]
	for one in sizes:
		if _apart(one) < _apart(best) - 0.001:
			best = one
	var page: Control = get_child(0)
	var times := minf(size.x / best.x, size.y / best.y) if scaled else 1.0
	page.scale = Vector2(times, times)
	# Not `size`: it would keep what the page needs at this moment, while its texts do not know their width yet.
	page.offset_right = page.offset_left + size.x / times
	page.offset_bottom = page.offset_top + size.y / times


func _apart(one: Vector2) -> float:
	return absf(log(size.x * one.y / (size.y * one.x)))
