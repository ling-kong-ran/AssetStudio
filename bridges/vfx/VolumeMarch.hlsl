// Function body of the workshop ray-marcher (src/vfxVolume.ts), shared by the Unity
// shader and the Unreal Custom node. Keep the constants in step with the workshop.
// In: entry, ray and key in box space (0..1, design axes), limit (march length allowed
// by the scene depth), pixel (screen position), the uniforms below, and the
// ASV_GAS_A, ASV_GAS_B (gas frames, rgb) and ASV_NOISE (detail lattice, rgba) lookups.
// Out: linear colour and alpha, before the instance tint.
#define ASV_GAS(x) lerp(ASV_GAS_A(x), ASV_GAS_B(x), Fraction)
float3 rd = normalize(ray);
float3 bound = step(0.0, rd) - entry;
float3 exits = float3(
    abs(rd.x) < 1e-6 ? 2.0 : bound.x / rd.x,
    abs(rd.y) < 1e-6 ? 2.0 : bound.y / rd.y,
    abs(rd.z) < 1e-6 ? 2.0 : bound.z / rd.z);
float chord = min(min(min(exits.x, exits.y), exits.z), limit);
if (chord < 0.001) return float4(0.0, 0.0, 0.0, 0.0);
float jitter = 0.42 + 0.16 * frac(52.982 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
float ds = chord / ceil(chord * Steps);
float opacity = 0.0;
float3 radiance = float3(0.0, 0.0, 0.0);
float3 edge = Tint * Tint;
float3 coal = edge * edge;
float3 hot = float3(0.98, 0.81, 0.23) + max(0.0, Tint.b - Tint.r) * float3(0.1, 1.2, 0.45);
float3 base = lerp(float3(0.23, 0.285, 0.41), Tint, 0.54) * SmokeShade;
float transmission = 1.0;
float rim = pow(max(0.0, dot(rd, key)), 3.0);
[loop] for (int i = 0; i < 384; i++) {
    if (i * ds >= chord || transmission < 0.006) break;
    float3 p = entry + rd * ((i + jitter) * ds);
    if (Band > 0.5) p.xz = (p.xz - 0.5) * 0.68 + 0.5;
    float3 w = p * float3(0.75, 0.44, 0.75) - float3(0.0, GasTime, 0.0);
    if (Burst > 0.5) {
        float3 radial = p - float3(0.5, 0.18 + 0.33 * GasTime, 0.5);
        w = radial * (0.54 + 0.48 * exp(-5.0 * GasTime));
    }
    w.x += Variation;
    if (FogBank > 0.5) w = p * float3(0.22, 0.6, 0.31) - float3(GasTime, 0.0, 0.0);
    float4 fine = ASV_NOISE(w) - 0.5;
    float4 micro = ASV_NOISE(w * 2.0 + 0.058 * fine.xyz) - 0.5;
    float4 grain = ASV_NOISE(w * 4.0 + 0.076 * micro.xyz + 0.11 * fine.xyz) - 0.5;
    float3 warp = fine.xyz + 0.51 * micro.xyz + 0.25 * grain.xyz;
    float3 margin = min(p, 1.0 - p);
    float3 q = p + warp * (Burst > 0.5 ? 0.11 : 0.06) * smoothstep(0.0, 0.075, margin);
    if (FogBank > 0.5) {
        q.y = p.y + 0.084 * sin(16.0 * p.x + 6.283 * GasTime + 2.0 * fine.w);
        q.xz += fine.xy * 0.12;
    } else if (Fire > 0.5 && Burst < 0.5) {
        q.xz = (q.xz - 0.5) * (0.93 + 0.69 * p.y) + 0.5;
    }
    float3 gas = ASV_GAS(q);
    if (max(gas.r, gas.g) < 0.006) continue;
    float turbulence = fine.w + 0.58 * micro.w + 0.34 * grain.w;
    float heat = gas.r * max(0.0, 1.0 + turbulence * 0.94);
    float soot = gas.g * max(0.0, 1.0 + 0.74 * turbulence);
    float3 source = float3(0.0, 0.0, 0.0);
    float density = 0.0;
    float cover = 0.0;
    if (Fire > 0.5) {
        float h = max(0.0, heat - (Burst > 0.5 ? 0.08 : 0.036));
        float front = smoothstep(0.04, 0.17, h) * (1.0 - smoothstep(0.17, 0.32, h));
        density = 11.0 * h + 9.0 * smoothstep(0.08, 0.38, h) + 5.0 * front;
        float core = smoothstep(0.44, 1.0, h);
        source = lerp(coal * 0.6, edge * 5.8, smoothstep(0.065, 0.5, h));
        source += core * core * (Tint * 5.0 + hot * 2.35) + edge * front * 1.55;
        if (Burst < 0.5) source *= 0.43 + 0.57 * smoothstep(0.006, 0.085, p.y);
        if (Burst > 0.5) cover = SmokeCover * max(0.0, soot - 1.08 * heat) * 98.0;
    } else {
        density = (FogBank > 0.5 ? 7.5 : 36.0) * soot;
        float3 nearLight = ASV_GAS(q + key * 0.021);
        float through = nearLight.g + ASV_GAS(q + key * 0.081).g;
        float shadow = 0.35 * gas.b + 0.65 * exp(-3.4 * through);
        source = base * (0.014 + KeyColor * (shadow * shadow * (1.48 + 0.59 * rim)));
        if (FogBank > 0.5) source = Tint * (0.5 + KeyColor * (0.48 * shadow));
        float3 bounce = Tint / max(0.01, max(max(Tint.r, Tint.g), Tint.b));
        source += Ignition * bounce * bounce * (0.17 * heat * heat + 0.06 * nearLight.r + 0.002) * (1.0 - shadow * 0.75);
    }
    float extinction = density * Amount + cover;
    float absorption = 1.0 - exp(-extinction * ds);
    float visible = transmission * absorption * density * Amount / max(0.0001, extinction);
    transmission *= 1.0 - absorption;
    radiance += visible * source;
    opacity += visible;
}
if (opacity < 0.002) return float4(0.0, 0.0, 0.0, 0.0);
float3 color = radiance / opacity;
if (Fire > 0.5) {
    color = 1.0 - exp(-color * (0.24 + 0.76 * opacity));
    opacity = opacity * rsqrt(0.022 + 0.978 * opacity);
}
return float4(color, opacity * Strength);
#undef ASV_GAS
