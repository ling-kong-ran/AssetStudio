using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace AssetStudio
{
    // Drop-in Editor receiver. A running editor consumes the same inbox as batchmode.
    [InitializeOnLoad]
    public static class AssetBridge
    {
        [Serializable] public class VfxMaterial {
            public string name; public int image; public float[] tint;
            public bool solid; public bool bothSides;
        }
        const string NonCommercialNotice = "AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).";
        // `prefab` is a prefab to create. `existing` instead names one an unconfirmed delivery left behind, which is only checked:
        // the project may use or have edited it since.
        [Serializable] public class Job { public string model; public string prefab; public string existing; public string licence; public VfxMaterial[] vfx; public string[] colliders; }
        internal static readonly System.Collections.Generic.HashSet<string> ImportedColliderNodes = new System.Collections.Generic.HashSet<string>(StringComparer.Ordinal);
        [Serializable] public class Result {
            public string error; public string editorVersion;
            public int objects; public int meshes; public int actions; public int materials; public int vfxMaterials; public string guid;
            // The prefab was already there and was checked, not written.
            public bool existingPrefab;
        }
        static double nextScan;
        static string Inbox => Path.GetFullPath("Library/AssetStudioBridge");
        static AssetBridge() { if (!Application.isBatchMode) EditorApplication.update += Poll; }
        static void Poll() {
            if (EditorApplication.timeSinceStartup < nextScan || EditorApplication.isCompiling || EditorApplication.isUpdating) return;
            nextScan = EditorApplication.timeSinceStartup + 0.6;
            if (!Directory.Exists(Inbox)) return;
            foreach (var file in Directory.GetFiles(Inbox, "*.job")) Process(file);
        }
        public static void ImportFromQueue() {
            var file = Environment.GetEnvironmentVariable("ASSETSTUDIO_UNITY_JOB");
            if (String.IsNullOrEmpty(file) || !File.Exists(file)) throw new InvalidOperationException("Missing import request");
            Process(file);
        }
        static int ApplyVfx(Job job, GameObject instance) {
            const string shaderPath = "Assets/AssetStudioAssets/AssetStudioVfx.shader";
            var folder = job.model.Substring(0, job.model.Length - "model.fbx".Length);
            AssetDatabase.ImportAsset(shaderPath, ImportAssetOptions.ForceSynchronousImport);
            var shader = AssetDatabase.LoadAssetAtPath<Shader>(shaderPath);
            if (shader == null || !shader.isSupported) throw new InvalidDataException("Missing VFX shader");
            var bound = new System.Collections.Generic.Dictionary<string, Material>();
            foreach (var renderer in instance.GetComponentsInChildren<Renderer>(true)) {
                var slots = renderer.sharedMaterials;
                for (int slot = 0; slot < slots.Length; slot++) {
                    string name = slots[slot].name;
                    if (!bound.TryGetValue(name, out var mat)) {
                        int index = Array.FindIndex(job.vfx, data => data.name == name);
                        if (index < 0) throw new InvalidDataException("Unknown VFX material " + name);
                        var data = job.vfx[index];
                        string path = folder + "vfx_" + index + ".mat";
                        mat = AssetDatabase.LoadAssetAtPath<Material>(path);
                        if (mat == null) {
                            if (File.Exists(path)) throw new IOException("Existing material " + path);
                            mat = new Material(shader);
                            var c = data.tint;
                            mat.color = new Color(c[0], c[1], c[2], c[3]).gamma;
                            mat.SetFloat("_Cull", data.bothSides ? 0 : 2);
                            mat.SetFloat("_DepthWrite", data.solid ? 1 : 0);
                            mat.renderQueue = data.solid ? 2000 : (name == "surface" ? 2998 : 3000);
                            if (data.image >= 0) {
                                string image = folder + "vfx_" + data.image + ".png";
                                AssetDatabase.ImportAsset(image, ImportAssetOptions.ForceSynchronousImport);
                                var texture = AssetDatabase.LoadAssetAtPath<Texture2D>(image);
                                if (texture == null) throw new InvalidDataException("Missing " + image);
                                mat.mainTexture = texture;
                            }
                            AssetDatabase.CreateAsset(mat, path);
                        }
                        bound.Add(name, mat);
                    }
                    slots[slot] = mat;
                }
                renderer.sharedMaterials = slots;
                PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
            }
            var animator = instance.GetComponent<Animator>();
            if (animator == null) animator = instance.AddComponent<Animator>();
            var clip = Array.Find(AssetDatabase.LoadAllAssetsAtPath(job.model),
                obj => obj is AnimationClip && !obj.name.StartsWith("__preview__")) as AnimationClip;
            if (clip == null) throw new InvalidDataException("Missing VFX timeline");
            string controllerPath = folder + "vfx.controller";
            var controller = AssetDatabase.LoadAssetAtPath<UnityEditor.Animations.AnimatorController>(controllerPath);
            if (controller == null) {
                if (File.Exists(controllerPath)) throw new IOException("Existing controller " + controllerPath);
                controller = UnityEditor.Animations.AnimatorController.CreateAnimatorControllerAtPathWithClip(controllerPath, clip);
            }
            animator.runtimeAnimatorController = controller;
            PrefabUtility.RecordPrefabInstancePropertyModifications(animator);
            return bound.Count;
        }
        static int CountVfxMaterials(Job job, GameObject prefab) {
            var folder = job.model.Substring(0, job.model.Length - "model.fbx".Length);
            var bound = new System.Collections.Generic.HashSet<Material>();
            foreach (var renderer in prefab.GetComponentsInChildren<Renderer>(true))
                foreach (var mat in renderer.sharedMaterials)
                    for (int i = 0; mat != null && i < job.vfx.Length; i++)
                        if (AssetDatabase.GetAssetPath(mat) == folder + "vfx_" + i + ".mat") bound.Add(mat);
            return bound.Count;
        }
        static void Process(string file) {
            string claimed = file + ".processing";
            try { File.Move(file, claimed); } catch (IOException) { return; }
            Result result = new Result { editorVersion = Application.unityVersion };
            GameObject instance = null;
            try {
                var job = JsonUtility.FromJson<Job>(File.ReadAllText(claimed));
                if (string.Equals(job.licence, "non-commercial", StringComparison.OrdinalIgnoreCase))
                    Debug.Log(NonCommercialNotice);
                // Jobs may only write a prefab next to the managed FBX.
                if (!System.Text.RegularExpressions.Regex.IsMatch(job.model ?? "", @"^Assets/AssetStudioAssets/glb-[0-9a-f]{64}/model\.fbx$")
                    || job.model.Substring(0, job.model.Length - 9) + "model.prefab" != (job.prefab ?? "") + (job.existing ?? ""))
                    throw new InvalidDataException("Invalid managed model path");
                bool isVfx = job.vfx != null && job.vfx.Length > 0;
                result.existingPrefab = !string.IsNullOrEmpty(job.existing);
                string prefabPath = result.existingPrefab ? job.existing : job.prefab;
                if (result.existingPrefab) {
                    AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport);
                    AssetDatabase.ImportAsset(prefabPath, ImportAssetOptions.ForceSynchronousImport);
                } else {
                    if (File.Exists(prefabPath)) throw new IOException("Existing prefab " + prefabPath);
                    ImportedColliderNodes.Clear();
                    AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);
                    var importer = AssetImporter.GetAtPath(job.model) as ModelImporter;
                    if (importer == null) throw new InvalidDataException("Missing FBX ModelImporter");
                    if (isVfx) {
                        var clips = importer.defaultClipAnimations;
                        foreach (var clip in clips) clip.loopTime = true;
                        importer.clipAnimations = clips;
                    }
                    bool needsReimport = false;
                    // Preserve baked MikkTSpace tangents and split normals from the baker (never recompute on import).
                    if (importer.importNormals != ModelImporterNormals.Import) {
                        importer.importNormals = ModelImporterNormals.Import;
                        needsReimport = true;
                    }
                    if (importer.importTangents != ModelImporterTangents.Import) {
                        importer.importTangents = ModelImporterTangents.Import;
                        needsReimport = true;
                    }
                    if (!importer.importAnimation || isVfx) {
                        // Keep the default take list or any project-authored clip ranges and loop settings.
                        importer.importAnimation = true;
                        needsReimport = true;
                    }
                    if (needsReimport) {
                        importer.SaveAndReimport();
                    }
                    var model = AssetDatabase.LoadAssetAtPath<GameObject>(job.model);
                    if (model == null) throw new InvalidDataException("ModelImporter could not load the FBX");
                    instance = (GameObject)PrefabUtility.InstantiatePrefab(model);
                    if (isVfx) result.vfxMaterials = ApplyVfx(job, instance);
                    var explicitColliders = new System.Collections.Generic.HashSet<string>(ImportedColliderNodes, StringComparer.Ordinal);
                    if (job.colliders != null) {
                        foreach (var cn in job.colliders)
                            if (!string.IsNullOrEmpty(cn)) explicitColliders.Add(cn);
                    }
                    foreach (var mf in instance.GetComponentsInChildren<MeshFilter>(true)) {
                        if (explicitColliders.Contains(mf.gameObject.name) && mf.sharedMesh != null) {
                            var mc = mf.gameObject.GetComponent<MeshCollider>();
                            if (mc == null) mc = mf.gameObject.AddComponent<MeshCollider>();
                            mc.sharedMesh = mf.sharedMesh;
                            mc.convex = true;
                            var mr = mf.gameObject.GetComponent<MeshRenderer>();
                            if (mr != null) mr.enabled = false;
                        }
                    }
                    PrefabUtility.SaveAsPrefabAsset(instance, prefabPath, out bool saved);
                    if (!saved) throw new InvalidDataException("Prefab could not be saved");
                    AssetDatabase.SaveAssets();
                }
                var verified = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
                if (verified == null) throw new InvalidDataException("Prefab could not be reloaded");
                if (isVfx && result.existingPrefab) result.vfxMaterials = CountVfxMaterials(job, verified);
                if (Array.IndexOf(AssetDatabase.GetDependencies(prefabPath), job.model) < 0)
                    throw new InvalidDataException("Saved prefab lost its source FBX");
                result.guid = AssetDatabase.AssetPathToGUID(prefabPath);
                var uniqueMats = new System.Collections.Generic.HashSet<Material>();
                foreach (var r in verified.GetComponentsInChildren<Renderer>(true))
                    foreach (var m in r.sharedMaterials)
                        if (m != null) uniqueMats.Add(m);
                result.materials = uniqueMats.Count;
                result.objects = verified.GetComponentsInChildren<Transform>(true).Length;
                foreach (var subAsset in AssetDatabase.LoadAllAssetsAtPath(job.model))
                    if (subAsset is AnimationClip clip && !clip.name.StartsWith("__preview__")) result.actions++;
                result.meshes = verified.GetComponentsInChildren<MeshFilter>(true).Length
                    + verified.GetComponentsInChildren<SkinnedMeshRenderer>(true).Length;
            } catch (Exception e) { result.error = e.Message; }
            finally { if (instance != null) UnityEngine.Object.DestroyImmediate(instance); }
            string tmp = file + ".tmp", output = file + ".result";
            File.WriteAllText(tmp, JsonUtility.ToJson(result)); File.Move(tmp, output);
            File.Delete(claimed);
        }
    }

    public class ColliderPropertyPostprocessor : AssetPostprocessor
    {
        void OnPostprocessGameObjectWithUserProperties(GameObject go, string[] propNames, object[] values) {
            if (propNames == null || values == null) return;
            for (int i = 0; i < propNames.Length && i < values.Length; i++) {
                if (!string.Equals(propNames[i], "assetstudio_collider", StringComparison.Ordinal)) continue;
                var val = values[i];
                bool isCol = (val is bool b && b)
                    || (val is int iv && iv != 0)
                    || (val is float fv && fv != 0f)
                    || (val is string sv && string.Equals(sv.Trim(), "true", StringComparison.OrdinalIgnoreCase));
                if (isCol) AssetBridge.ImportedColliderNodes.Add(go.name);
            }
        }
    }
}
