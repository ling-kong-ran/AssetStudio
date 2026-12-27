// Gas: light given off and taken away along each line of sight.
shader_type spatial;
render_mode unshaded, blend_premul_alpha, depth_draw_never, depth_test_disabled, cull_front, skip_vertex_transform, shadows_disabled, fog_disabled;
#include "effect_volume.gdshaderinc"
