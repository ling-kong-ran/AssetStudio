@tool
class_name StudioLook
extends Node
## Shows the states of the control it lies in, several at once and with transitions, and makes the control as large as its content.
##
## The styles of the states are those of the control itself: change "hover", "pressed" and the others in its Theme Overrides,
## each a whole style that differs from "normal" in what the state changes. For a control that can stay pressed, "pressed" is
## how it looks while it is on. States for which the control has no style are in [member styles].

## The order in which states apply; a later one goes over an earlier one.
const ORDER: Array[String] = ["selected", "hover", "focused", "pressed", "disabled"]

## What else a state changes: rows of [code]{"state": name, "set": {"path/to/node:property": value}}[/code], applied from first to last.
@export var looks: Array = []
## Styles of states that have no place in the theme of the control, by the name of the state.
@export var styles: Dictionary = {}
## Properties of a style that a state sets although they are the same in "normal", by the name of the state.
@export var keeps: Dictionary = {}
@export_group("Transition")
@export var seconds := 0.0
@export var transition: Tween.TransitionType = Tween.TRANS_LINEAR
@export var ease: Tween.EaseType = Tween.EASE_IN_OUT
@export_group("Size")
## What the control has to be large enough for.
@export var content: NodePath
@export var least := Vector2.ZERO
@export var wider := false
@export var higher := false

var _control: Control
var _box: Control  # shows the style
var _content: Control
var _hover := false
var _held := false
var _usable := true
var _focus_mode := Control.FOCUS_ALL
var _shown := []
var _waiting := false
var _tween: Tween
var _rest := {}  # what the looks change, as it is without any state
var _style: StyleBox  # the one that is seen, made of those of the states
var _calm := {}  # its properties without any state
var _style_of := {}  # state -> {property: value}


func _ready() -> void:
	_control = get_parent()
	_content = get_node_or_null(content)
	if _content:
		_content.minimum_size_changed.connect(_fit)
		_fit()
	if Engine.is_editor_hint():
		return
	_box = _control.get_node_or_null(^"Box") if _control is Range else _control
	if _box:
		_read_styles()
	for row: Dictionary in looks:
		for at: String in row.set:
			if at not in _rest:
				_rest[at] = _read(at)
	# Every change of a state draws the control anew.
	_control.draw.connect(_look_again)
	_control.mouse_entered.connect(func(): _hover = true; _look_again())
	_control.mouse_exited.connect(func(): _hover = false; _look_again())
	if _control is BaseButton:
		_control.button_down.connect(func(): _held = true; _look_again())
		_control.button_up.connect(func(): _held = false; _look_again())
	elif _control is Slider:
		_control.drag_started.connect(func(): _held = true; _look_again())
		_control.drag_ended.connect(func(_changed): _held = false; _look_again())
		_control.gui_input.connect(_on_slider_input)
	_show(false)


## The states the control is in.
func states() -> Array:
	var enabled: bool = not _control.disabled if _control is BaseButton else _control.editable if &"editable" in _control else true
	var is_so := {
		"selected": _control is BaseButton and _control.toggle_mode and _control.button_pressed,
		"hover": enabled and _hover,
		# A click gives the focus without showing it, except where a person types.
		"focused": _control.has_focus(not _control is LineEdit),
		"pressed": enabled and _held,
		"disabled": not enabled,
	}
	return ORDER.filter(func(state): return is_so[state])


func _look_again() -> void:
	if not _waiting:
		_waiting = true
		_show.call_deferred(true)


func _show(slowly: bool) -> void:
	_waiting = false
	var now := states()
	if now == _shown and slowly:
		return
	_shown = now
	if ("disabled" not in now) != _usable:  # what cannot be used does not get the focus
		_usable = not _usable
		if not _usable and _control.focus_mode:
			_focus_mode = _control.focus_mode
		_control.focus_mode = _focus_mode if _usable else Control.FOCUS_NONE
	if _tween:
		_tween.kill()
		_tween = null
	var wanted := _rest.duplicate()
	for row: Dictionary in looks:
		if row.state in now:
			wanted.merge(row.set, true)
	for at: String in wanted:
		var cut := at.find(":")
		_change(get_node(NodePath("../" + at.left(cut))), NodePath(at.substr(cut + 1)), _read(at), wanted[at], slowly)
	if _style:
		var paint := _calm.duplicate()
		for state in now:
			paint.merge(_style_of.get(state, {}), true)
		for property: StringName in paint:
			_change(_style, NodePath(property), _style.get(property), paint[property], slowly)


func _change(target: Object, property: NodePath, from: Variant, to: Variant, slowly: bool) -> void:
	if typeof(from) == typeof(to) and from == to:
		return
	if not slowly or seconds <= 0 or typeof(from) != typeof(to) or typeof(to) not in [TYPE_INT, TYPE_FLOAT, TYPE_VECTOR2, TYPE_VECTOR4, TYPE_COLOR]:
		target.set_indexed(property, to)
		return
	if not _tween:
		_tween = create_tween().set_parallel().set_trans(transition).set_ease(ease)
	_tween.tween_property(target, property, to, seconds)


func _read(at: String) -> Variant:
	var cut := at.find(":")
	return get_node(NodePath("../" + at.left(cut))).get_indexed(NodePath(at.substr(cut + 1)))


# ---------------------------------------------------------------------------------------------------- styles
## Theme styles of the control that hold the look of a state. core_daemon/ui_design/engines/godot_nodes.py has the same table.
func _slots() -> Dictionary:
	if _control is BaseButton:
		return {"selected": "pressed", "hover": "hover", "focused": "focus", "disabled": "disabled"} if _control.toggle_mode \
				else {"hover": "hover", "focused": "focus", "pressed": "pressed", "disabled": "disabled"}
	return {"focused": "focus", "disabled": "read_only"} if _control is LineEdit else {}


func _read_styles() -> void:
	var normal := "normal" if _box == _control else "panel"
	var found := styles.duplicate()
	var slots := _slots()
	for state: String in slots:
		if _box.has_theme_stylebox_override(slots[state]):
			found[state] = _box.get_theme_stylebox(slots[state])
	if found.is_empty():
		_everywhere(normal, _box.get_theme_stylebox(normal))
		return
	_style = _box.get_theme_stylebox(normal).duplicate()
	for property in _style.get_property_list():
		if property.usage & PROPERTY_USAGE_STORAGE and not property.name.begins_with("resource_") and property.name != "script":
			_calm[property.name] = _style.get(property.name)
	for state: String in found:
		_style_of[state] = {}
		for property: String in _calm:
			var value: Variant = found[state].get(property)
			if value != _calm[property] or property in keeps.get(state, []):
				_style_of[state][property] = value
	_everywhere(normal, _style)


## The control draws one style in every state; which one that is, is decided here.
func _everywhere(normal: String, style: StyleBox) -> void:
	_box.add_theme_stylebox_override(normal, style)
	for slot: String in ["hover", "pressed", "hover_pressed", "disabled"] if _control is BaseButton else ["read_only"] if _control is LineEdit else []:
		_box.add_theme_stylebox_override(slot, style)
	if _box == _control:
		_box.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


# ---------------------------------------------------------------------------------------------------- size and keys
func _fit() -> void:
	var needed := _content.get_combined_minimum_size() + Vector2(_content.offset_left - _content.offset_right, _content.offset_top - _content.offset_bottom)
	_control.custom_minimum_size = Vector2(maxf(least.x, needed.x) if wider else least.x, maxf(least.y, needed.y) if higher else least.y)


## Godot moves a slider by its step; one without steps goes a twentieth of the way with every press.
func _on_slider_input(event: InputEvent) -> void:
	if _control.step > 0 or not _control.editable:
		return
	var way := int(event.is_action_pressed("ui_right", true)) - int(event.is_action_pressed("ui_left", true))
	if _control is VSlider:
		way = int(event.is_action_pressed("ui_up", true)) - int(event.is_action_pressed("ui_down", true))
	elif _control.is_layout_rtl():
		way = -way
	if way:
		_control.value += way * (_control.max_value - _control.min_value) / 20
		_control.accept_event()
