shader_type sky;
// The sky as it is seen, and what lights the scene from all around: inside of a room that is the light of its walls, not of the sky.

uniform sampler2D seen : source_color, filter_linear, repeat_enable, hint_default_black;
uniform sampler2D around : source_color, filter_linear, repeat_enable, hint_default_black;
uniform float seen_energy = 1.0;
uniform float around_energy = 1.0;

void sky() {
	COLOR = AT_CUBEMAP_PASS ? texture(around, SKY_COORDS).rgb * around_energy : texture(seen, SKY_COORDS).rgb * seen_energy;
}
