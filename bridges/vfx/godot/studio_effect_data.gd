@tool
class_name StudioEffectData
extends Resource
## A compiled effect: the tables and pictures every AssetStudio player replays, and the gas recordings it needs.
## All effects that show the same resource share one copy of its textures and meshes. Call `prepare()` on a loading
## screen to avoid the pause of decoding them at the first use.

const DATA_WIDTH := 2048

@export var bytes: PackedByteArray:
	set(value):
		bytes = value
		_prepared = false
## The licence this effect was exported under, as in its manifest.
@export var licence := ""
## Recording name to its PNG and size: {"png": PackedByteArray, "size": [x, y, z], "frames": n}
@export var gases: Dictionary:
	set(value):
		gases = value
		_prepared = false

var header: Dictionary
var floats: PackedFloat32Array
var table: ImageTexture
var pictures := {}
var recordings := {}
var shapes: Array[ArrayMesh] = []
var _prepared := false
var _problem := ""


## Decodes everything once. Returns why it failed, or an empty text.
func prepare() -> String:
	if not _prepared:
		_prepared = true
		_problem = _decode()
	return _problem


func _decode() -> String:
	header = {}
	pictures = {}
	recordings = {}
	shapes = []
	if bytes.size() < 8 or bytes.slice(0, 4).get_string_from_ascii() != "AVX2":
		return "not a compiled effect"
	var length := bytes.decode_u32(4)
	var parsed = JSON.parse_string(bytes.slice(8, 8 + length).get_string_from_utf8())
	if not parsed is Dictionary:
		return "damaged header"
	if int(parsed.get("version", 0)) != 3:
		return "the player does not know format %s, export the effect again" % parsed.get("version", 0)
	var base := 8 + length
	var end := bytes.size() - base
	for span in parsed.pictures.values():
		end = mini(end, int(span[0]))
	var numbers := bytes.slice(base, base + end)
	floats = numbers.to_float32_array()
	var height := maxi(1, ceili(numbers.size() / 16.0 / DATA_WIDTH))
	var full := numbers.duplicate()
	full.resize(DATA_WIDTH * height * 16)
	table = ImageTexture.create_from_image(Image.create_from_data(DATA_WIDTH, height, false, Image.FORMAT_RGBAF, full))
	for name in parsed.pictures:
		var span: Array = parsed.pictures[name]
		var image := Image.new()
		if image.load_png_from_buffer(bytes.slice(base + int(span[0]), base + int(span[0]) + int(span[1]))) != OK:
			return "damaged picture '%s'" % name
		if name == "lattice":
			pictures[name] = _lattice(image)
		else:
			image.convert(Image.FORMAT_RGBA8)
			image.generate_mipmaps()
			pictures[name] = ImageTexture.create_from_image(image)
	for name in parsed.gases:
		if not gases.has(name):
			return "gas recording '%s' is missing" % name
		var frames := _gas(gases[name])
		if frames.is_empty():
			return "damaged gas recording '%s'" % name
		recordings[name] = frames
	for shape in parsed.geometries:
		shapes.append(_shape(shape, numbers))
	header = parsed
	return ""


func _shape(shape: Dictionary, numbers: PackedByteArray) -> ArrayMesh:
	var n := int(shape.vertices)
	var points := PackedVector3Array()
	var normals := PackedVector3Array()
	var uvs := PackedVector2Array()
	points.resize(n)
	normals.resize(n)
	uvs.resize(n)
	var p := int(shape.positions)
	var q := int(shape.normals)
	var u := int(shape.uvs)
	for i in n:
		points[i] = Vector3(floats[p + i * 3], floats[p + i * 3 + 1], floats[p + i * 3 + 2])
		normals[i] = Vector3(floats[q + i * 3], floats[q + i * 3 + 1], floats[q + i * 3 + 2])
		uvs[i] = Vector2(floats[u + i * 2], floats[u + i * 2 + 1])
	var indices := numbers.slice(int(shape.indices) * 4, (int(shape.indices) + int(shape.count)) * 4).to_int32_array()
	# Godot's front faces wind the other way round.
	for i in range(0, indices.size(), 3):
		var keep := indices[i + 1]
		indices[i + 1] = indices[i + 2]
		indices[i + 2] = keep
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = points
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh


# 32 cells in each direction and four channels, packed as one grey picture.
func _lattice(image: Image) -> ImageTexture3D:
	image.convert(Image.FORMAT_L8)
	var grey := image.get_data()
	var slices: Array[Image] = []
	for z in 32:
		var bytes := PackedByteArray()
		bytes.resize(32 * 32 * 4)
		for y in 32:
			for x in 32:
				for c in 4:
					bytes[(y * 32 + x) * 4 + c] = grey[(c * 32 + y) * 1024 + z * 32 + x]
		slices.append(Image.create_from_data(32, 32, false, Image.FORMAT_RGBA8, bytes))
	var texture := ImageTexture3D.new()
	texture.create(Image.FORMAT_RGBA8, 32, 32, 32, false, slices)
	return texture


# A line of the picture holds X within Z; frames lie below each other. One frame is a 3D texture (X, Z, Y).
# Alpha holds how far away the nearest gas is.
func _gas(entry: Dictionary) -> Array:
	var image := Image.new()
	if image.load_png_from_buffer(entry.png) != OK:
		return []
	image.convert(Image.FORMAT_RGBA8)
	var bytes := image.get_data()
	var x := int(entry.size[0])
	var y := int(entry.size[1])
	var z := int(entry.size[2])
	var line := x * z * 4
	var out := []
	for f in int(entry.frames):
		var slices: Array[Image] = []
		for k in y:
			var from := (f * y + k) * line
			slices.append(Image.create_from_data(x, z, false, Image.FORMAT_RGBA8, bytes.slice(from, from + line)))
		var texture := ImageTexture3D.new()
		texture.create(Image.FORMAT_RGBA8, x, z, y, false, slices)
		out.append(texture)
	return out
