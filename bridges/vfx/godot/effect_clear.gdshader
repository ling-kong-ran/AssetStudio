// Solid bodies that let the scene behind them through. Godot takes the picture of it before it draws anything transparent.
shader_type spatial;
render_mode depth_draw_always, cull_disabled, skip_vertex_transform, specular_schlick_ggx;
#define CLEAR
#include "effect_lit.gdshaderinc"
