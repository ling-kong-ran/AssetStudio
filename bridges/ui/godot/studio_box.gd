@tool
class_name StudioBox
extends StyleBox
## A box with what StyleBoxFlat lacks: gradients, soft shadows, lines of any width, also see-through ones over the fill, and
## round corners that differ in width and height where lines do.

const STEPS := 10  # pieces of every round corner

@export var fill := Color(0, 0, 0, 0):
	set(value): fill = value; emit_changed()
## Goes over the whole box instead of the fill.
@export var gradient: Gradient:
	set(value): gradient = value; _texture = null; emit_changed()
## The gradient runs from the middle to the edge.
@export var radial := false:
	set(value): radial = value; _texture = null; emit_changed()
## Where the gradient runs to, in degrees: 0 to the right, 90 down.
@export var angle := 0.0:
	set(value): angle = value; emit_changed()
## A line inside the edge.
@export var line := Color(0, 0, 0, 0):
	set(value): line = value; emit_changed()
## Left, top, right, bottom.
@export var line_widths := Vector4.ZERO:
	set(value): line_widths = value; emit_changed()
## Top left, top right, bottom right, bottom left.
@export var radii := Vector4.ZERO:
	set(value): radii = value; emit_changed()
@export_group("Shadow")
## A white picture of the shadow around the box.
@export var shadow: Texture2D:
	set(value): shadow = value; emit_changed()
@export var shadow_color := Color(0, 0, 0, 0):
	set(value): shadow_color = value; emit_changed()
## What of the picture belongs to its edges and is not stretched: left, top, right, bottom.
@export var shadow_slice := Vector4.ZERO:
	set(value): shadow_slice = value; emit_changed()
## How far the picture goes past the box.
@export var shadow_reach := Vector4.ZERO:
	set(value): shadow_reach = value; emit_changed()
@export_group("Place")
## How far the box lies inside of the place it is drawn in.
@export var inset := Vector4.ZERO:
	set(value): inset = value; emit_changed()
## For a bar in the middle of a higher place: how thick it is. 0: it takes all of it.
@export var thickness := 0.0:
	set(value): thickness = value; emit_changed()
## The thickness goes from left to right.
@export var upright := false:
	set(value): upright = value; emit_changed()

var _texture: Texture2D


func _draw(item: RID, rect: Rect2) -> void:
	rect = rect.grow_individual(-inset.x, -inset.y, -inset.z, -inset.w)
	if thickness > 0:
		rect = Rect2(rect.position.x + (rect.size.x - thickness) / 2, rect.position.y, thickness, rect.size.y) if upright \
				else Rect2(rect.position.x, rect.position.y + (rect.size.y - thickness) / 2, rect.size.x, thickness)
	if rect.size.x <= 0 or rect.size.y <= 0:
		return
	if shadow and shadow_color.a > 0:
		var around := rect.grow_individual(shadow_reach.x, shadow_reach.y, shadow_reach.z, shadow_reach.w)
		RenderingServer.canvas_item_add_nine_patch(item, around, Rect2(Vector2.ZERO, shadow.get_size()), shadow.get_rid(),
				Vector2(shadow_slice.x, shadow_slice.y), Vector2(shadow_slice.z, shadow_slice.w),
				RenderingServer.NINE_PATCH_STRETCH, RenderingServer.NINE_PATCH_STRETCH, true, shadow_color)
	var corners := _fitting(rect.size)
	var soft := 0.5 / _scale()  # half a px of the screen
	if gradient or fill.a > 0:
		_add_fill(item, rect, corners, soft)
	if line.a > 0 and line_widths != Vector4.ZERO:
		_add_line(item, rect, corners, soft)


func _scale() -> float:
	var drawn := get_current_item_drawn()
	return maxf(drawn.get_screen_transform().get_scale().x, 0.01) if drawn and drawn.is_inside_tree() else 1.0


## Radii that are too large for the box shrink together.
func _fitting(size: Vector2) -> Vector4:
	var fits := 1.0
	for pair: Array in [[size.x, radii.x + radii.y], [size.y, radii.y + radii.z], [size.x, radii.z + radii.w], [size.y, radii.w + radii.x]]:
		if pair[1] > pair[0]:
			fits = minf(fits, pair[0] / pair[1])
	return radii * fits


## The edge of the box moved inside by the widths, each corner as STEPS pieces, so that two of them have points that belong together.
func _outline(rect: Rect2, corners: Vector4, widths: Vector4) -> PackedVector2Array:
	var inner := rect.grow_individual(-widths.x, -widths.y, -widths.z, -widths.w)
	var out := PackedVector2Array()
	for i in 4:
		var right := i == 1 or i == 2
		var down := i >= 2
		var bend := Vector2(maxf(corners[i] - (widths.z if right else widths.x), 0), maxf(corners[i] - (widths.w if down else widths.y), 0))
		var middle := Vector2(inner.end.x - bend.x if right else inner.position.x + bend.x, inner.end.y - bend.y if down else inner.position.y + bend.y)
		for step in STEPS + 1:
			out.append(middle + bend * Vector2.from_angle(PI + (i + float(step) / STEPS) * PI / 2))
	return out


func _add_fill(item: RID, rect: Rect2, corners: Vector4, soft: float) -> void:
	var points := _outline(rect, corners, Vector4.ONE * soft)
	var count := points.size()
	points.append_array(_outline(rect, corners, Vector4.ONE * -soft))
	points.append(rect.get_center())
	var tone := Color.WHITE if gradient else fill
	var colors := PackedColorArray()
	colors.resize(points.size())
	colors.fill(tone)
	var indices := PackedInt32Array()
	for i in count:
		var next := (i + 1) % count
		indices.append_array([2 * count, i, next, i, count + i, count + next, i, count + next, next])
		colors[count + i] = Color(tone, 0)
	if not gradient:
		RenderingServer.canvas_item_add_triangle_array(item, indices, points, colors)
		return
	var places := PackedVector2Array()
	var way := Vector2.from_angle(deg_to_rad(angle))
	var length := absf(way.x) * rect.size.x + absf(way.y) * rect.size.y
	for point in points:
		places.append((point - rect.position) / rect.size if radial else Vector2((point - rect.get_center()).dot(way) / length + 0.5, 0.5))
	RenderingServer.canvas_item_add_triangle_array(item, indices, points, colors, places, PackedInt32Array(), PackedFloat32Array(), _gradient_texture().get_rid())


func _gradient_texture() -> Texture2D:
	if not _texture:
		if radial:
			_texture = GradientTexture2D.new()
			_texture.fill = GradientTexture2D.FILL_RADIAL
			_texture.fill_from = Vector2(0.5, 0.5)
			_texture.fill_to = Vector2(1, 0.5)
			_texture.width = 256
			_texture.height = 256
		else:
			_texture = GradientTexture1D.new()
			_texture.width = 1024
		_texture.gradient = gradient
	return _texture


func _add_line(item: RID, rect: Rect2, corners: Vector4, soft: float) -> void:
	# A side without a line has no soft edge either: its four outlines are one.
	var softs := Vector4()
	for i in 4:
		softs[i] = minf(soft, line_widths[i] / 2)
	var clear := Color(line, 0)
	var points := PackedVector2Array()
	var colors := PackedColorArray()
	for ring: Array in [[-softs, clear], [softs, line], [line_widths - softs, line], [line_widths + softs, clear]]:
		var outline := _outline(rect, corners, ring[0])
		points.append_array(outline)
		for _i in outline.size():
			colors.append(ring[1])
	var count := points.size() / 4
	var indices := PackedInt32Array()
	for ring in 3:
		for i in count:
			var next := (i + 1) % count
			indices.append_array([ring * count + i, (ring + 1) * count + i, (ring + 1) * count + next, ring * count + i, (ring + 1) * count + next, ring * count + next])
	RenderingServer.canvas_item_add_triangle_array(item, indices, points, colors)
