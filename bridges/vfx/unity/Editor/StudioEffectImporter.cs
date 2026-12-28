using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEditor.Compilation;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace AssetStudio
{
    /// <summary>Turns an exported effect into a prefab. Its tables, pictures and meshes lie inside the same asset.</summary>
    [ScriptedImporter(3, "studioeffect")]
    public sealed class StudioEffectImporter : ScriptedImporter
    {
        static readonly string[] Shaders = { "EffectGlow", "EffectLit", "EffectClear", "EffectBend", "EffectVolume", "EffectPicture" };

        // The shaders lie next to the scripts of the player, wherever the project keeps them.
        static string PathOf(string shader)
        {
            string player = CompilationPipeline.GetAssemblyDefinitionFilePathFromAssemblyName("AssetStudio.Vfx");
            return Path.GetDirectoryName(player).Replace('\\', '/') + "/" + shader + ".shader";
        }

        // Unity imports these first when both are new or have changed.
        static string[] GatherDependenciesFromSourceFile(string path) { return Array.ConvertAll(Shaders, PathOf); }

        byte[] bytes;
        int start;
        AssetImportContext context;
        StudioEffectData data;

        public override void OnImportAsset(AssetImportContext ctx)
        {
            context = ctx;
            bytes = File.ReadAllBytes(ctx.assetPath);
            if (bytes.Length < 8 || Encoding.ASCII.GetString(bytes, 0, 4) != "AVX2") throw new InvalidDataException("not a compiled effect");
            int length = checked((int)BitConverter.ToUInt32(bytes, 4));
            start = 8 + length;
            data = ScriptableObject.CreateInstance<StudioEffectData>();
            var header = data.header = JsonUtility.FromJson<StudioEffectData.Header>(Encoding.UTF8.GetString(bytes, 8, length));
            if (header.version != 3) throw new InvalidDataException("the player does not know format " + header.version);
            data.name = header.name;

            var prefab = new GameObject(header.name);
            var effect = prefab.AddComponent<StudioEffect>();
            var shaders = Array.ConvertAll(Shaders, Load);
            data.glow = shaders[0];
            data.lit = shaders[1];
            data.clear = shaders[2];
            data.bend = shaders[3];
            data.volume = shaders[4];
            data.picture = shaders[5];

            var floats = Table(header);
            var pictures = new Dictionary<string, Texture2D>();
            foreach (var picture in header.pictures)
            {
                if (picture.name == "lattice") data.lattice = Lattice(picture);
                else pictures[picture.name] = Picture(picture);
            }
            pictures.TryGetValue("noise", out data.noise);
            data.gases = Array.ConvertAll(header.recordings, Gas);
            var meshes = new Dictionary<string, Mesh>();
            foreach (var phase in header.phases)
                foreach (var draw in phase.draws)
                {
                    draw.track = Track(draw, floats);
                    if (draw.type == "light" || draw.type == "shake") continue;
                    if (draw.type != "volume")
                    {
                        draw.mask = pictures[draw.look.mask];
                        if (!string.IsNullOrEmpty(draw.look.metalRough))
                            draw.metalRough = pictures[draw.look.metalRough];
                        if (!string.IsNullOrEmpty(draw.look.detailNormal))
                            draw.detailNormal = pictures[draw.look.detailNormal];
                        if (!string.IsNullOrEmpty(draw.look.occlusion))
                            draw.occlusion = pictures[draw.look.occlusion];
                    }
                    string key = draw.type == "strips" ? "strips " + draw.strips + " " + draw.points : draw.type == "volume" ? "box" : "shape " + draw.geometry;
                    key += " " + draw.count;
                    if (!meshes.TryGetValue(key, out draw.mesh)) meshes[key] = draw.mesh = Shape(key, draw, floats);
                    draw.reach = Reach(draw, floats);
                }

            foreach (var point in header.points)
            {
                point.way = new float[point.frames * 4];
                Array.Copy(floats, point.rows * 4, point.way, 0, point.way.Length);
            }
            effect.Data = data;
            // The game has to say first what moves the outside places.
            effect.autoPlay = header.points.Length == 0;
            ctx.AddObjectToAsset("effect", prefab);
            ctx.AddObjectToAsset("data", data);
            ctx.SetMainObject(prefab);
        }

        Shader Load(string file)
        {
            string path = PathOf(file);
            context.DependsOnArtifact(path);
            var shader = AssetDatabase.LoadAssetAtPath<Shader>(path);
            // One that is there and not ready brings this importer back when it is.
            if (!File.Exists(path)) context.LogImportError("Missing " + path + ". Unpack the whole package, the player folder included.");
            return shader;
        }

        // Kept on the graphics card only, not in memory a second time.
        void Keep(UnityEngine.Object made, string name)
        {
            made.name = name;
            var fields = new SerializedObject(made);
            var readable = fields.FindProperty("m_IsReadable");
            if (readable != null)
            {
                readable.boolValue = false;
                fields.ApplyModifiedPropertiesWithoutUndo();
            }
            context.AddObjectToAsset(name, made);
        }

        float[] Table(StudioEffectData.Header header)
        {
            int end = bytes.Length - start;
            foreach (var p in header.pictures) end = Math.Min(end, p.at);
            foreach (var r in header.recordings) end = Math.Min(end, r.at);
            int height = Math.Max(1, (end + StudioEffectData.TableWidth * 16 - 1) / (StudioEffectData.TableWidth * 16));
            var floats = new float[StudioEffectData.TableWidth * height * 4];
            Buffer.BlockCopy(bytes, start, floats, 0, end);
            data.table = new Texture2D(StudioEffectData.TableWidth, height, TextureFormat.RGBAFloat, false, true) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
            data.table.SetPixelData(floats, 0);
            data.table.Apply(false);
            Keep(data.table, "table");
            return floats;
        }

        // The pixels of a picture, the top row first.
        Color32[] Pixels(int at, int length, string name, out int width, out int height)
        {
            var png = new byte[length];
            Buffer.BlockCopy(bytes, start + at, png, 0, length);
            var image = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
            if (!image.LoadImage(png)) throw new InvalidDataException("damaged picture '" + name + "'");
            width = image.width;
            height = image.height;
            var upward = image.GetPixels32();
            DestroyImmediate(image);
            var rows = new Color32[upward.Length];
            for (int y = 0; y < height; y++) Array.Copy(upward, (height - 1 - y) * width, rows, y * width, width);
            return rows;
        }

        Texture2D Picture(StudioEffectData.Picture picture)
        {
            var pixels = Pixels(picture.at, picture.length, picture.name, out int width, out int height);
            bool repeats = picture.name == "noise";
            var made = new Texture2D(width, height, TextureFormat.RGBA32, true, true)
            {
                filterMode = FilterMode.Trilinear, wrapMode = repeats ? TextureWrapMode.Repeat : TextureWrapMode.Clamp, anisoLevel = repeats ? 1 : 8
            };
            made.SetPixels32(pixels);
            made.Apply(true);
            Keep(made, picture.name);
            return made;
        }

        static Texture3D Solid(int width, int height, int depth, Color32[] voxels, TextureWrapMode wrap)
        {
            var made = new Texture3D(width, height, depth, GraphicsFormat.R8G8B8A8_UNorm, TextureCreationFlags.None) { filterMode = FilterMode.Bilinear, wrapMode = wrap };
            made.SetPixels32(voxels);
            made.Apply(false);
            return made;
        }

        // 32 cells in each direction and four channels, packed as one grey picture.
        Texture3D Lattice(StudioEffectData.Picture picture)
        {
            var grey = Pixels(picture.at, picture.length, picture.name, out int width, out int height);
            if (width != 1024 || height != 128) throw new InvalidDataException("the lattice has the wrong size");
            var voxels = new Color32[32 * 32 * 32];
            for (int z = 0; z < 32; z++)
                for (int y = 0; y < 32; y++)
                    for (int x = 0; x < 32; x++)
                    {
                        int from = y * 1024 + z * 32 + x, channel = 32 * 1024;
                        voxels[(z * 32 + y) * 32 + x] = new Color32(grey[from].r, grey[from + channel].r, grey[from + 2 * channel].r, grey[from + 3 * channel].r);
                    }
            var made = Solid(32, 32, 32, voxels, TextureWrapMode.Repeat);
            Keep(made, "lattice");
            return made;
        }

        // A line of the picture holds X within Z; frames lie below each other. One frame is a 3D texture (X, Z, Y).
        StudioEffectData.Gas Gas(StudioEffectData.Recording recording)
        {
            var pixels = Pixels(recording.at, recording.length, recording.name, out int width, out int height);
            int x = recording.size[0], y = recording.size[1], z = recording.size[2], size = x * y * z;
            if (width != x * z || height != y * recording.frames) throw new InvalidDataException("gas recording '" + recording.name + "' has the wrong size");
            var frames = new Texture3D[recording.frames];
            for (int f = 0; f < frames.Length; f++)
            {
                var voxels = new Color32[size];
                Array.Copy(pixels, f * size, voxels, 0, size);
                frames[f] = Solid(x, z, y, voxels, TextureWrapMode.Clamp);
                Keep(frames[f], recording.name + " " + f);
            }
            return new StudioEffectData.Gas { name = recording.name, frames = frames };
        }

        static float[] Track(StudioEffectData.Draw draw, float[] floats)
        {
            if (draw.type == "light" || draw.type == "shake")
            {
                var all = new float[draw.frames * draw.count * 8];
                Array.Copy(floats, draw.rows * 4, all, 0, all.Length);
                return all;
            }
            if (draw.type != "volume" || string.IsNullOrEmpty(draw.gas)) return new float[0];
            var moments = new float[draw.frames];
            for (int f = 0; f < moments.Length; f++) moments[f] = floats[(draw.rows + f * draw.count * StudioEffectData.TexelsOf("volume") + 3) * 4];
            return moments;
        }

        // Every copy lies in the mesh with its number, so that a layer is one ordinary renderer.
        Mesh Shape(string name, StudioEffectData.Draw draw, float[] floats)
        {
            Vector3[] at, normals;
            Vector2[] uvs;
            var strip = new List<float>();
            int[] indices;
            if (draw.type == "strips")
            {
                at = new Vector3[draw.strips * draw.points * 2];
                normals = new Vector3[at.Length];
                uvs = new Vector2[at.Length];
                var triangles = new List<int>();
                for (int s = 0; s < draw.strips; s++)
                    for (int p = 0; p < draw.points; p++)
                    {
                        int k = strip.Count;
                        for (int side = 0; side < 2; side++)
                        {
                            uvs[k + side] = new Vector2(side, p);
                            strip.Add(s);
                        }
                        if (p > 0) triangles.AddRange(new[] { k - 2, k, k - 1, k - 1, k, k + 1 });
                    }
                indices = triangles.ToArray();
            }
            else if (draw.type == "volume")
            {
                at = new Vector3[8];
                for (int i = 0; i < 8; i++) at[i] = new Vector3((i & 1) - .5f, (i >> 1 & 1) - .5f, (i >> 2) - .5f);
                normals = new Vector3[8];
                uvs = new Vector2[8];
                // Counter-clockwise from outside in the effect's space, like every shape of the compiler.
                indices = new[] { 0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3 };
            }
            else
            {
                var shape = data.header.geometries[draw.geometry];
                at = new Vector3[shape.vertices];
                normals = new Vector3[shape.vertices];
                uvs = new Vector2[shape.vertices];
                for (int i = 0; i < shape.vertices; i++)
                {
                    at[i] = new Vector3(floats[shape.positions + i * 3], floats[shape.positions + i * 3 + 1], floats[shape.positions + i * 3 + 2]);
                    normals[i] = new Vector3(floats[shape.normals + i * 3], floats[shape.normals + i * 3 + 1], floats[shape.normals + i * 3 + 2]);
                    uvs[i] = new Vector2(floats[shape.uvs + i * 2], floats[shape.uvs + i * 2 + 1]);
                }
                indices = new int[shape.count];
                Buffer.BlockCopy(bytes, start + shape.indices * 4, indices, 0, shape.count * 4);
            }
            int n = at.Length;
            var allAt = new Vector3[n * draw.count];
            var allNormals = new Vector3[n * draw.count];
            var allUvs = new Vector2[n * draw.count];
            var which = new Vector2[n * draw.count];
            var all = new int[indices.Length * draw.count];
            for (int c = 0; c < draw.count; c++)
            {
                Array.Copy(at, 0, allAt, c * n, n);
                Array.Copy(normals, 0, allNormals, c * n, n);
                Array.Copy(uvs, 0, allUvs, c * n, n);
                // Preserve the vertex's index in the pose tables if Unity reorders the mesh.
                for (int i = 0; i < n; i++) which[c * n + i] = new Vector2(c, strip.Count > 0 ? strip[i] : i);
                // A front goes clockwise in Unity, and the picture is the same as in the effect's space: every triangle turns round.
                for (int i = 0; i < indices.Length; i++) all[c * indices.Length + i] = indices[i - i % 3 + (3 - i % 3) % 3] + c * n;
            }
            var mesh = new Mesh { indexFormat = allAt.Length > 65535 ? UnityEngine.Rendering.IndexFormat.UInt32 : UnityEngine.Rendering.IndexFormat.UInt16 };
            mesh.SetVertices(allAt);
            mesh.SetNormals(allNormals);
            mesh.SetUVs(0, allUvs);
            mesh.SetUVs(1, which);
            mesh.SetTriangles(all, 0, false);
            mesh.bounds = new Bounds(Vector3.zero, Vector3.one * 2); // the renderer gets its own
            Keep(mesh, name);
            return mesh;
        }

        float Reach(StudioEffectData.Draw draw, float[] floats)
        {
            Func<int, Vector3> three = at => new Vector3(floats[at], floats[at + 1], floats[at + 2]);
            float line = 0;
            if (draw.type == "strips")
                for (int i = 0, n = draw.sets * draw.strips * draw.points; i < n; i++)
                {
                    int at = (draw.lines + i * draw.texels) * 4;
                    line = Mathf.Max(line, three(at).magnitude + floats[at + 3] / 2);
                }
            if (draw.rows < 0) return line;
            float shape = draw.type == "strips" ? line : draw.type == "volume" ? .87f : 0, lift = 0;
            if (draw.type == "instances")
            {
                var g = data.header.geometries[draw.geometry];
                for (int i = 0; i < g.vertices; i++) shape = Mathf.Max(shape, three(g.positions + i * 3).magnitude);
                for (int i = 0; i < g.vertices * g.poseCount; i++) shape = Mathf.Max(shape, three(g.poseBase * 4 + i * 8).magnitude);
                if (draw.relief)
                    for (int i = 0; i < 64; i++) lift = Mathf.Max(lift, Mathf.Abs(floats[(draw.look.lut + i) * 4 + 3]));
            }
            float reach = 0;
            for (int i = 0, n = draw.frames * draw.count, texels = StudioEffectData.TexelsOf(draw.type); i < n; i++)
            {
                int at = (draw.rows + i * texels) * 4;
                if (floats[at + 3] < 0) continue;
                var scale = three(at + 8);
                float largest = Mathf.Max(Mathf.Abs(scale.x), Mathf.Max(Mathf.Abs(scale.y), Mathf.Abs(scale.z)));
                reach = Mathf.Max(reach, three(at).magnitude + shape * largest + lift * Mathf.Abs(scale.y));
            }
            return reach;
        }
    }
}
