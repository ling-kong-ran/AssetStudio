using System;
using UnityEngine;

namespace AssetStudio
{
    /// <summary>
    /// A compiled effect as the importer unpacked it: the tables, pictures and meshes every copy of the effect shares.
    /// </summary>
    public sealed class StudioEffectData : ScriptableObject
    {
        public const int TableWidth = 2048;

        [Serializable] public sealed class Marker { public string name, phase; public float frame; }
        /// <summary>A place outside the effect that the game moves. `way` is its preview: place and the way come so far, for each frame.</summary>
        [Serializable] public sealed class Point { public string name; public float memory; public int rows, frames; public float[] way; }
        [Serializable] public sealed class Picture { public string name; public int at, length; [NonSerialized] public Texture2D made; }
        [Serializable] public sealed class Recording { public string name; public int at, length, frames; public int[] size; }
        [Serializable] public sealed class Geometry { public int vertices, positions, normals, uvs, indices, count, poseBase, poseCount; }
        [Serializable]
        public sealed class Look
        {
            public string blend, colorBy, mask, metalRough, detailNormal, occlusion;
            public float[] metalRoughU, metalRoughV, detailNormalU, detailNormalV, occlusionU, occlusionV;
            public int lut;
            public int mapping;
            public bool rgba;
            public float edge, rim, roughness, metallic, clear, bump, amount, warp;
            public int response;
            public float[] noise, scale, flow, sheet;
        }
        [Serializable]
        public sealed class Draw
        {
            public string layer, type, facing, field, gas;
            public int order, first, frames, count, rows, length, geometry, lines, sets, strips, points, texels, hold, ramp;
            public bool attached, body, curved, relief, shadows;
            public float param, skin, detail, detailScale, chord, metres, tile;
            public int[] held;
            public float[] normal, drift;
            public Look look;
            // Worked out by the importer.
            /// <summary>Metres from the origin of the effect to the farthest thing this layer draws.</summary>
            public float reach;
            /// <summary>The rows that are read here and not on the graphics card: lamps, shaking, and the time of a gas recording.</summary>
            public float[] track;
            public Mesh mesh;
            public Texture2D mask, metalRough, detailNormal, occlusion;
        }
        [Serializable]
        public sealed class Phase
        {
            public string id;
            public int frames, repeats, tail;
            public bool loop;
            public float fade;
            public float[] travel;
            public Draw[] draws;
        }
        [Serializable]
        public sealed class Header
        {
            public int version, fps, total;
            public float radius, memory;
            public string name, licence;
            public Marker[] markers;
            public Point[] points;
            public Phase[] phases;
            public Geometry[] geometries;
            public Picture[] pictures;
            public Recording[] recordings;
        }
        [Serializable] public sealed class Gas { public string name; public Texture3D[] frames; }

        public Header header;
        public Texture2D table, noise;
        public Texture3D lattice;
        public Gas[] gases;
        public Shader glow, lit, clear, bend, volume, picture;

        Material[][] materials;
        Material taking;

        /// <summary>The material of a layer. All copies of an effect use the same one; what changes goes into property blocks.</summary>
        internal Material MaterialOf(int phase, int draw)
        {
            if (materials == null) materials = new Material[header.phases.Length][];
            var row = materials[phase] ?? (materials[phase] = new Material[header.phases[phase].draws.Length]);
            return row[draw] ? row[draw] : row[draw] = Make(header.phases[phase], header.phases[phase].draws[draw]);
        }

        /// <summary>The material that takes the picture of the scene in the built-in pipeline.</summary>
        internal Material Taking()
        {
            return taking ? taking : taking = new Material(picture) { name = "Picture", hideFlags = HideFlags.HideAndDontSave, renderQueue = 3000 };
        }

        internal Texture3D[] FramesOf(string gas)
        {
            return Array.Find(gases, g => g.name == gas).frames;
        }

        void OnDisable()
        {
            if (taking) DestroyImmediate(taking);
            if (materials == null) return;
            foreach (var row in materials)
                if (row != null)
                    foreach (var material in row)
                        if (material) DestroyImmediate(material);
            materials = null;
        }

        /// <summary>Seconds between two remembered moments of an outside place.</summary>
        internal float StepOf(int point) { return point < 0 ? 1 : header.points[point].memory / (StudioEffect.History - 2); }

        static float On(bool value) { return value ? 1 : 0; }

        static Vector4 Four(float[] v)
        {
            return new Vector4(v[0], v.Length > 1 ? v[1] : 0, v.Length > 2 ? v[2] : 0, v.Length > 3 ? v[3] : 0);
        }

        static int Place(string value, params string[] known)
        {
            int i = Array.IndexOf(known, value);
            if (i < 0) throw new InvalidOperationException("AssetStudio: unknown value '" + value + "', known are " + string.Join(", ", known));
            return i;
        }

        public static int TexelsOf(string type)
        {
            return new[] { 3, 3, 7, 2, 2 }[Place(type, "instances", "strips", "volume", "light", "shake")];
        }

        Material Make(Phase phase, Draw draw)
        {
            bool gas = draw.type == "volume";
            int blend = gas ? 0 : Place(draw.look.blend, "add", "mix", "lit", "refract");
            bool solid = blend == 2 && draw.look.clear == 0;
            var m = new Material(gas ? volume : solid ? lit : blend == 2 ? clear : blend == 3 ? bend : glow) { name = draw.layer, hideFlags = HideFlags.HideAndDontSave };
            // Draw order follows the list of layers; clear bodies and bending layers show the solid scene and come before the others.
            m.renderQueue = solid ? 2450 : blend >= 2 ? 3000 : 3001 + Mathf.Clamp(draw.order, 0, 127);
            m.SetTexture("av_data", table);
            m.SetFloat("av_history_step", header.memory / (StudioEffect.History - 2));
            m.SetFloat("av_row_base", Mathf.Max(0, draw.rows));
            m.SetFloat("av_row_count", draw.count);
            m.SetFloat("av_row_texels", TexelsOf(draw.type));
            m.SetFloat("av_fade", phase.fade);
            m.SetFloat("av_body_length", draw.length);
            m.SetFloat("av_wraps", On(draw.body && phase.loop && draw.length == phase.frames));
            m.SetFloat("av_body", On(draw.body));
            m.SetFloat("av_attached", On(draw.attached));
            if (gas)
            {
                m.SetTexture("av_lattice", lattice);
                m.SetFloat("av_field", Place(draw.field, "recorded", "ellipsoid", "column", "slab", "torus"));
                m.SetFloat("av_param", draw.param);
                m.SetFloat("av_skin", draw.skin);
                m.SetFloat("av_detail", draw.detail);
                m.SetFloat("av_detail_scale", draw.detailScale);
                m.SetVector("av_drift", Four(draw.drift));
                m.SetFloat("av_ramp_base", draw.ramp);
                m.SetFloat("av_loop_seconds", phase.loop ? phase.frames / (float)header.fps : 0);
                return m;
            }
            var look = draw.look;
            m.SetTexture("av_mask", draw.mask);
            if (!string.IsNullOrEmpty(look.metalRough))
            {
                m.SetTexture("av_metal_rough", draw.metalRough);
                m.SetVector("av_metal_rough_u", Four(look.metalRoughU));
                m.SetVector("av_metal_rough_v", Four(look.metalRoughV));
            }
            if (!string.IsNullOrEmpty(look.detailNormal))
            {
                m.SetTexture("av_detail_normal", draw.detailNormal);
                m.SetVector("av_detail_normal_u", Four(look.detailNormalU));
                m.SetVector("av_detail_normal_v", Four(look.detailNormalV));
            }
            if (!string.IsNullOrEmpty(look.occlusion))
            {
                m.SetTexture("av_occlusion", draw.occlusion);
                m.SetVector("av_occlusion_u", Four(look.occlusionU));
                m.SetVector("av_occlusion_v", Four(look.occlusionV));
            }
            if (noise) m.SetTexture("av_noise", noise);
            m.SetFloat("av_lut_base", look.lut);
            m.SetFloat("av_mapping", look.mapping);
            m.SetFloat("av_rgba", On(look.rgba));
            m.SetFloat("av_color_by", Place(look.colorBy, "life", "value", "along", "across", "grazing"));
            m.SetVector("av_noise_channel", Four(look.noise));
            m.SetVector("av_noise_scale", Four(look.scale));
            m.SetVector("av_noise_flow", Four(look.flow));
            m.SetVector("av_sheet", Four(look.sheet));
            m.SetFloat("av_noise_amount", look.amount);
            m.SetFloat("av_noise_warp", look.warp);
            m.SetFloat("av_edge", look.edge);
            m.SetFloat("av_rim", look.rim);
            m.SetFloat("av_roughness", look.roughness);
            m.SetFloat("av_metallic", look.metallic);
            m.SetFloat("av_clear", look.clear);
            m.SetFloat("av_bump", look.bump);
            m.SetFloat("av_response", look.response);
            m.SetFloat("av_covers", On(blend == 1));
            bool strip = draw.type == "strips";
            m.SetFloat("av_strips", On(strip));
            m.SetFloat("av_curved", On(draw.curved));
            m.SetFloat("av_relief", On(draw.relief));
            if (!strip)
            {
                var shape = header.geometries[draw.geometry];
                m.SetVector("av_poses", new Vector4(shape.poseBase, shape.vertices, shape.poseCount, 0));
                m.SetFloat("av_facing", Place(draw.facing, "none", "camera", "axis"));
                return m;
            }
            m.SetFloat("av_facing", Place(draw.facing, "flat", "camera"));
            m.SetFloat("av_trail", On(draw.rows < 0));
            m.SetFloat("av_line_base", draw.lines);
            m.SetFloat("av_line_sets", draw.sets);
            m.SetFloat("av_line_strips", draw.strips);
            m.SetFloat("av_line_points", draw.points);
            m.SetFloat("av_line_texels", draw.texels);
            m.SetFloat("av_hold", draw.hold);
            m.SetVector("av_normal_axis", Four(draw.normal));
            m.SetVector("av_held", new Vector4(draw.held[0], draw.held[1]));
            m.SetVector("av_held_step", new Vector4(StepOf(draw.held[0]), StepOf(draw.held[1])));
            m.SetFloat("av_chord", draw.chord);
            m.SetFloat("av_metres", draw.metres);
            m.SetFloat("av_tile", draw.tile);
            return m;
        }
    }
}
