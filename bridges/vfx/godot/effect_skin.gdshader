// The same with a skin like that of a liquid, which mirrors, and the scene behind it seen through it.
shader_type spatial;
render_mode unshaded, blend_premul_alpha, depth_draw_never, depth_test_disabled, cull_front, skip_vertex_transform, shadows_disabled, fog_disabled;
#define SKIN
#include "effect_volume.gdshaderinc"
