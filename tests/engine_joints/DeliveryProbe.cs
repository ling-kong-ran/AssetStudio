// Run after a fresh editor import with -executeMethod DeliveryProbe.Run.
// Place the unpacked Model folder in Assets and this probe in Assets/Editor.
// Exercises high-to-low baked assets with glTFast's built-in metallic shader.
using System;
using System.IO;
using System.Linq;
using AssetStudioTools;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

public static class DeliveryProbe
{
    [Serializable] class Item { public string name; public string type; }
    [Serializable] class Inventory { public Item[] colliders; public Item[] renderNodes; public Item[] joints; }

    static void Require(bool value, string message)
    {
        if (!value) throw new InvalidOperationException(message);
    }

    public static void Run()
    {
        const string folder = "Assets/Model";
        var inventory = JsonUtility.FromJson<Inventory>(File.ReadAllText(folder + "/colliders.json"));
        var motion = JsonUtility.FromJson<Inventory>(File.ReadAllText(folder + "/joints.json"));
        var path = AssetStudioPrefab.Build(folder);
        AssetDatabase.SaveAssets();
        AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(path);
        Require(prefab, "Cannot reload saved prefab");
        var instance = Object.Instantiate(prefab);
        try
        {
            var colliders = instance.GetComponentsInChildren<MeshCollider>(true);
            Require(colliders.Length == inventory.colliders.Length, "Collider count");
            Require(colliders.All(x => x.convex && x.sharedMesh && x.sharedMesh.vertexCount >= 4), "Convex hull");
            var nodes = instance.GetComponentsInChildren<Transform>(true);
            foreach (var row in inventory.renderNodes)
                Require(nodes.Any(t => t.name == row.name), "Missing part " + row.name);
            var joints = instance.GetComponentsInChildren<AssetStudioJoint>(true);
            Require(joints.Length == motion.joints.Count(j => j.type != "fixed"), "Joint count");
            foreach (var j in joints)
            {
                var pose = j.transform.localPosition;
                var rotation = j.transform.localRotation;
                float limit = j.Type == AssetStudioJoint.Kind.Spin ? 45 :
                    Mathf.Abs(j.Max) > Mathf.Abs(j.Min) ? j.Max : j.Min;
                j.Value = limit;
                Require(Mathf.Approximately(j.Value, limit), "Travel " + j.name);
                Require(Vector3.Distance(pose, j.transform.localPosition) > 1e-6f ||
                        Quaternion.Angle(rotation, j.transform.localRotation) > 0.001f, "Frozen " + j.name);
                j.Value = 0;
                Require(Vector3.Distance(pose, j.transform.localPosition) < 1e-4f &&
                        Quaternion.Angle(rotation, j.transform.localRotation) < 0.1f, "Rest " + j.name);
            }
            var lods = instance.GetComponent<LODGroup>().GetLODs();
            Require(lods.Length == 3, "LOD count");
            int last = int.MaxValue;
            for (int i = 0; i < lods.Length; ++i)
            {
                var renderers = lods[i].renderers;
                Require(renderers.Length >= inventory.renderNodes.Length, "Missing renderers " + i);
                int tris = 0, dual = 0, count = 0, textured = 0, normal = 0, channels = 0;
                foreach (var renderer in renderers)
                {
                    var mesh = renderer.GetComponent<MeshFilter>().sharedMesh;
                    Require(mesh != null && mesh.vertexCount > 0, "Empty mesh");
                    Require(mesh.HasVertexAttribute(UnityEngine.Rendering.VertexAttribute.Color), "Missing tint");
                    if (mesh.HasVertexAttribute(UnityEngine.Rendering.VertexAttribute.TexCoord1)) ++dual;
                    for (int s = 0; s < mesh.subMeshCount; ++s) tris += (int)mesh.GetIndexCount(s) / 3;
                    foreach (var mat in renderer.sharedMaterials)
                    {
                        Require(mat && mat.shader && mat.shader.name != "Hidden/InternalErrorShader", "Material");
                        int uv = i == 0 ? 1 : 0;
                        Require(mat.HasProperty("baseColorTexture_texCoord") &&
                            mat.GetFloat("baseColorTexture_texCoord") == 0 &&
                            mat.GetFloat("normalTexture_texCoord") == uv &&
                            mat.GetFloat("metallicRoughnessTexture_texCoord") == uv &&
                            mat.GetTexture("metallicRoughnessTexture") &&
                            mat.IsKeywordEnabled("_NORMALMAP") && mat.IsKeywordEnabled("_METALLICGLOSSMAP"),
                            $"Incorrect PBR bindings on LOD{i} {mat.name} in {mat.shader.name}");
                        if (uv == 1)
                            Require(mat.IsKeywordEnabled("_OCCLUSION") &&
                                mat.GetFloat("occlusionTexture_texCoord") == uv &&
                                mat.GetTexture("occlusionTexture"),
                                "Baked occlusion missing on " + mat.name);
                        ++channels;
                        ++count;
                        if (mat.GetTexturePropertyNames().Any(k => mat.GetTexture(k) &&
                            (k == "_MainTex" || k.ToLowerInvariant().Contains("basecolor") ||
                            k.ToLowerInvariant().Contains("basemap")))) ++textured;
                        if (mat.GetTexturePropertyNames().Any(k => mat.GetTexture(k) &&
                            (k == "_BumpMap" || k.ToLowerInvariant().Contains("normal")))) ++normal;
                    }
                }
                Debug.Log($"ASSETSTUDIO_LEVEL level={i} renders={renderers.Length} tris={tris} dual={dual} slots={count} base={textured} normal={normal} checkedPbr={channels}");
                Require(tris > 0 && tris <= last && count > 0 && textured == count && normal == count, "LOD " + i);
                if (i == 0) Require(dual == renderers.Length, "Missing bake UV");
                last = tris;
            }
            Debug.Log($"ASSETSTUDIO_PROBE parts={inventory.renderNodes.Length} colliders={colliders.Length} joints={joints.Length} PASS");
        }
        finally { Object.DestroyImmediate(instance); }
    }
}
