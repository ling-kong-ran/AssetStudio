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
        const string NonCommercialNotice = "AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).";
        // `prefab` is a prefab to create. `existing` instead names one an unconfirmed delivery left behind, which is only checked:
        // the project may use or have edited it since. `update` names one whose FBX was replaced by a newer version of the model.
        [Serializable] public class Job { public string model; public string prefab; public string existing; public string update; public string licence; public string[] colliders; }
        internal static readonly System.Collections.Generic.HashSet<string> ImportedColliderNodes = new System.Collections.Generic.HashSet<string>(StringComparer.Ordinal);
        [Serializable] public class Result {
            public string error; public string editorVersion;
            public int objects; public int meshes; public int actions; public int materials; public string guid;
            // The prefab was already there and was checked, not written.
            public bool existingPrefab;
            // The prefab stayed and follows the new FBX.
            public bool updatedPrefab;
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
        static void AddColliders(GameObject root, System.Collections.Generic.HashSet<string> names) {
            foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true)) {
                if (!names.Contains(mf.gameObject.name) || mf.sharedMesh == null) continue;
                var mc = mf.gameObject.GetComponent<MeshCollider>();
                if (mc == null) mc = mf.gameObject.AddComponent<MeshCollider>();
                mc.sharedMesh = mf.sharedMesh;
                mc.convex = true;
                var mr = mf.gameObject.GetComponent<MeshRenderer>();
                if (mr != null) mr.enabled = false;
            }
        }
        // The prefab is a variant of the FBX: reimporting the FBX is what updates it. Its GUID, the import settings and whatever
        // the project changed on it stay. `job.colliders` lists only the collider parts this version adds.
        static void UpdatePrefab(Job job) {
            if (!File.Exists(job.update)) throw new FileNotFoundException("Missing prefab " + job.update);
            AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);
            if (AssetDatabase.LoadAssetAtPath<GameObject>(job.model) == null) throw new InvalidDataException("ModelImporter could not load the FBX");
            AssetDatabase.ImportAsset(job.update, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);
            if (job.colliders == null || job.colliders.Length == 0) return;
            var contents = PrefabUtility.LoadPrefabContents(job.update);
            try {
                AddColliders(contents, new System.Collections.Generic.HashSet<string>(job.colliders, StringComparer.Ordinal));
                PrefabUtility.SaveAsPrefabAsset(contents, job.update, out bool saved);
                if (!saved) throw new InvalidDataException("Prefab could not be saved");
            } finally { PrefabUtility.UnloadPrefabContents(contents); }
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
                    || job.model.Substring(0, job.model.Length - 9) + "model.prefab" != (job.prefab ?? "") + (job.existing ?? "") + (job.update ?? ""))
                    throw new InvalidDataException("Invalid managed model path");
                result.existingPrefab = !string.IsNullOrEmpty(job.existing);
                result.updatedPrefab = !string.IsNullOrEmpty(job.update);
                string prefabPath = result.updatedPrefab ? job.update : result.existingPrefab ? job.existing : job.prefab;
                if (result.updatedPrefab) {
                    UpdatePrefab(job);
                } else if (result.existingPrefab) {
                    AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport);
                    AssetDatabase.ImportAsset(prefabPath, ImportAssetOptions.ForceSynchronousImport);
                } else {
                    if (File.Exists(prefabPath)) throw new IOException("Existing prefab " + prefabPath);
                    ImportedColliderNodes.Clear();
                    AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);
                    var importer = AssetImporter.GetAtPath(job.model) as ModelImporter;
                    if (importer == null) throw new InvalidDataException("Missing FBX ModelImporter");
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
                    if (!importer.importAnimation) {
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
                    var explicitColliders = new System.Collections.Generic.HashSet<string>(ImportedColliderNodes, StringComparer.Ordinal);
                    if (job.colliders != null) {
                        foreach (var cn in job.colliders)
                            if (!string.IsNullOrEmpty(cn)) explicitColliders.Add(cn);
                    }
                    AddColliders(instance, explicitColliders);
                    PrefabUtility.SaveAsPrefabAsset(instance, prefabPath, out bool saved);
                    if (!saved) throw new InvalidDataException("Prefab could not be saved");
                    AssetDatabase.SaveAssets();
                }
                var verified = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
                if (verified == null) throw new InvalidDataException("Prefab could not be reloaded");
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
