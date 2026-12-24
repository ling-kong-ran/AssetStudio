class_name StudioFitLabel
extends Label
## Makes its letters smaller until the text fits, down to half their size.
##
## Label.resize_font_to_fit does the same, but tells the containers around it nothing about how much room the text needs.

## The largest size of the letters.
@export var largest := 16
## The width, or the height, comes from outside and not from the text.
@export var wide := false
@export var high := false

var _known := []


func _ready() -> void:
	draw.connect(_look_again)
	_look_again()


## Every change of the text, the language and the size draws the label anew.
func _look_again() -> void:
	var now := [text, TranslationServer.get_locale(), size if wide and high else Vector2(size.x, 0) if wide else Vector2(0, size.y) if high else Vector2.ZERO]
	if now != _known:
		_known = now
		_fit.call_deferred()


func _fit() -> void:
	var room := Vector2(size.x if wide else INF, size.y if high else INF)
	for axis in 2:
		if custom_maximum_size[axis] >= 0:
			room[axis] = custom_maximum_size[axis]
	var words := atr(text, translation_context)
	if uppercase:
		words = words.to_upper()
	var letters := get_theme_font("font")
	var chosen := largest
	while chosen > ceili(largest / 2.0) and not _fits(words, letters, chosen, room):
		chosen -= 1
	if chosen != get_theme_font_size("font_size"):
		add_theme_font_size_override("font_size", chosen)


func _fits(words: String, letters: Font, letter_size: int, room: Vector2) -> bool:
	var breaks := TextServer.BREAK_MANDATORY
	if autowrap_mode:
		breaks |= TextServer.BREAK_WORD_BOUND | TextServer.BREAK_ADAPTIVE
	var needed := letters.get_multiline_string_size(words, HORIZONTAL_ALIGNMENT_LEFT, room.x if autowrap_mode and room.x < INF else -1.0, letter_size, -1, breaks)
	var lines := roundi(needed.y / letters.get_height(letter_size))
	return needed.x <= room.x + 1 and needed.y <= room.y + 1 and (max_lines_visible < 0 or lines <= max_lines_visible)
