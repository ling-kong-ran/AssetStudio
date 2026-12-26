// How the pictures of a material of glTF lie on a surface, for every render pipeline. Each has two rows of numbers: `_ST`, the tiling and
// the offset that Unity knows, and `_Turn`, what a turned picture adds to them (x, y) and the UV set that it lies on (z).
#define PLACED(name) Placed(first, second, name##_ST, name##_Turn)

// `first`: the UV sets 0 and 1 of a point, `second`: 2 and 3.
float2 Placed(float4 first, float4 second, float4 tiling, float4 turn)
{
    float4 two = turn.z < 1.5 ? first : second;
    float2 at = turn.z == 0 || turn.z == 2 ? two.xy : two.zw;
    return at * tiling.xy + at.yx * turn.xy + tiling.zw;
}

// The tangents of a mesh follow its UV set 0. Whether a picture of bumps lies as they do.
bool AlongTangents(float4 tiling, float4 turn)
{
    return all(tiling.xy > 0) && !any(turn.xyz);
}

// Turns the normal of a surface by the bumps of a picture that lies otherwise, along the sides that glTF gives a picture, which the tangents
// of a mesh are, too. They are found from how it lies on the screen.
float3 Raised(float3 bump, float3 normal, float3 position, float2 at)
{
    float3 x = ddx(position), y = ddy(position), a = cross(y, normal), b = cross(normal, x);
    float2 over = ddx(at), along = ddy(at);
    // Where the picture grows to the right and up. The way up is that one; the way to the right stands upright on it, on the side of the other.
    float3 grows = a * over.x + b * along.x, up = a * over.y + b * along.y;
    float size = dot(up, up), seen = dot(x, a) < 0 ? -1 : 1;
    up *= size > 0 ? rsqrt(size) * seen : 0;
    float3 right = cross(up, normal);
    right *= dot(right, grows) * seen < 0 ? -1 : 1;
    return normalize(right * bump.x + up * bump.y + normal * bump.z);
}
