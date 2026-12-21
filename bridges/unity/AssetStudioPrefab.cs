// Unity Editor 6000.3 + glTFast. Place this file in any Assets/Editor folder.
// Select a folder under Assets containing lod0.glb, lod1.glb, lod2.glb and colliders.json.
// An optional joints.json also needs AssetStudioJoint.cs outside the Editor folder.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace AssetStudioTools
{
    public static class AssetStudioPrefab
    {
        const string Menu = "Assets/AssetStudio/Build game prefab";
        const string NonCommercialNotice = "AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).";
        static readonly float[] Thresholds = { .25f, .10f, .001f };

        [DataContract]
        sealed class Manifest { [DataMember] public string licence = null; }

        [DataContract]
        sealed class Document
        {
            [DataMember] public Hull[] colliders = null;
            [DataMember] public Hull[] renderNodes = null;
        }
        [DataContract]
        sealed class Hull
        {
            [DataMember] public string name = null;
            [DataMember] public string part = null;
            [DataMember] public string type = null;
            [DataMember] public float[][] points = null;
            [DataMember] public float[] matrix = null;
            public string PartName => string.IsNullOrEmpty(part) ? name : part;
        }
        [DataContract]
        sealed class JointList { [DataMember] public Joint[] joints = null; }
        [DataContract]
        sealed class Joint
        {
            [DataMember] public string name = null;
            [DataMember] public string type = null;
            [DataMember] public string parent = null;
            [DataMember] public float[] axis = null;
            [DataMember] public float[] origin = null;
            [DataMember] public float[] range = null;
        }

        [MenuItem(Menu, true)]
        static bool SelectedFolder()
        {
            string path = AssetDatabase.GetAssetPath(Selection.activeObject);
            return path.StartsWith("Assets/") && AssetDatabase.IsValidFolder(path);
        }

        [MenuItem(Menu)]
        static void BuildSelected()
        {
            string path = Build(AssetDatabase.GetAssetPath(Selection.activeObject));
            Selection.activeObject = AssetDatabase.LoadAssetAtPath<GameObject>(path);
            EditorGUIUtility.PingObject(Selection.activeObject);
            Debug.Log("Created " + path);
        }

        static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidDataException(message);
        }

        // glTFast reflects X. glTF matrices in the collider file are column-major.
        static void CheckPivot(Transform node, Hull hull, int level)
        {
            var m = hull.matrix;
            Require(m != null && m.Length == 16, "Missing matrix for " + hull.name);
            var actual = node.localToWorldMatrix;
            for (int i = 0; i < 16; ++i)
            {
                float expected = m[i] * ((i % 4 == 0) ^ (i / 4 == 0) ? -1f : 1f);
                Require(Mathf.Abs(actual[i] - expected) < .00002f,
                    $"LOD{level} transform mismatch for {hull.name}. Check axes and hierarchy.");
            }
        }

        // Incremental convex hull. Only the supplied part-local points define the mesh.
        static Mesh CollisionMesh(Hull hull)
        {
            Require(hull.type == "convex" && hull.points != null && hull.points.Length >= 4,
                "Expected a convex point cloud for " + hull.name);
            var v = hull.points.Select(p =>
            {
                Require(p != null && p.Length == 3 && p.All(float.IsFinite), "Invalid hull point");
                return new Vector3(-p[0], p[1], p[2]);
            }).ToArray();
            var bounds = new Bounds(v[0], Vector3.zero);
            foreach (var pt in v) bounds.Encapsulate(pt);
            float size = bounds.size.magnitude;
            Require(size > 0, "Empty hull " + hull.name);
            var w = v.Select(x => (x - bounds.center) / size).ToArray();
            var ids = Enumerable.Range(0, v.Length).ToArray();
            int a = 0;
            int b = ids.OrderByDescending(i => (w[i] - w[a]).sqrMagnitude).First();
            Vector3 Normal(int x, int y, int z) => Vector3.Cross(w[y]-w[x], w[z]-w[x]);
            int c = ids.OrderByDescending(i => Normal(a,b,i).sqrMagnitude).First();
            var axis = Normal(a,b,c).normalized;
            int d = ids.OrderByDescending(i => Mathf.Abs(Vector3.Dot(axis, w[i]-w[a]))).First();
            const float tolerance = 1e-6f;
            Require(Mathf.Abs(Vector3.Dot(axis,w[d]-w[a])) > tolerance, "Flat hull " + hull.name);
            var inside = (w[a]+w[b]+w[c]+w[d]) * .25f;
            var faces = new List<(int i,int j,int k)>();
            void Add(int i, int j, int k)
            {
                if (Vector3.Dot(Normal(i,j,k), inside-w[i]) > 0) faces.Add((j,i,k));
                else faces.Add((i,j,k));
            }
            Add(a,b,c); Add(a,c,d); Add(a,b,d); Add(b,c,d);
            foreach (int k in ids)
            {
                if (k == a || k == b || k == c || k == d) continue;
                var border = new HashSet<(int,int)>();
                void Edge(int x, int y) { if (!border.Remove((y,x))) border.Add((x,y)); }
                for (int f = faces.Count-1; f >= 0; --f)
                {
                    var t = faces[f];
                    var n = Normal(t.i,t.j,t.k);
                    if (Vector3.Dot(n,w[k]-w[t.i]) <= tolerance*n.magnitude) continue;
                    Edge(t.i,t.j); Edge(t.j,t.k); Edge(t.k,t.i);
                    faces.RemoveAt(f);
                }
                foreach (var edge in border) Add(edge.Item1,edge.Item2,k);
            }
            Require(faces.Count >= 4 && faces.Count <= 255, "Unsupported convex hull size for " + hull.name);
            var mesh = new Mesh { name = hull.name + " hull", vertices = v,
                triangles = faces.SelectMany(t => new[]{t.i,t.j,t.k}).ToArray() };
            mesh.RecalculateBounds();
            return mesh;
        }

        // Parts keep their world pose under the joint parent. The runtime component is found by
        // name, so assets without joints still build when only this Editor script is installed.
        static void AddJoints(string folder, Transform root, Dictionary<string,Transform> parts)
        {
            string path = folder + "/joints.json";
            if (!File.Exists(path)) return;
            JointList doc;
            using (var input = File.OpenRead(path))
                doc = (JointList)new DataContractJsonSerializer(typeof(JointList)).ReadObject(input);
            var joints = doc?.joints ?? new Joint[0];
            Require(joints.All(j => j != null && j.name != null && parts.ContainsKey(j.name)
                && (j.parent == null || parts.ContainsKey(j.parent))) && joints.Select(j => j.name).Distinct().Count()
                == joints.Length, "joints.json must name unique parts listed in colliders.json.");
            var parentOf = joints.Where(j => j.parent != null).ToDictionary(j => j.name, j => j.parent);
            foreach (var j in joints)
            {
                int depth = 0;
                for (var p = j.name; parentOf.TryGetValue(p, out p);)
                    Require(++depth <= joints.Length, "Cyclic joint parent at " + j.name);
                Require(j.type == "fixed" || (j.type == "hinge" || j.type == "spin" || j.type == "slide")
                    && j.axis?.Length == 3 && (j.origin == null || j.origin.Length == 3)
                    && (j.type == "spin" || j.range?.Length == 2),
                    "Unsupported joint " + j.name);
            }
            var component = AppDomain.CurrentDomain.GetAssemblies()
                .Select(a => a.GetType("AssetStudioTools.AssetStudioJoint")).FirstOrDefault(t => t != null);
            Require(component != null || joints.All(j => j.type == "fixed"),
                "joints.json needs AssetStudioJoint.cs in a folder outside Assets/Editor.");
            foreach (var j in joints)
                if (j.parent != null) parts[j.name].SetParent(parts[j.parent], true);
            foreach (var j in joints.Where(j => j.type != "fixed"))
                component.GetMethod("Setup").Invoke(parts[j.name].gameObject.AddComponent(component),
                    new object[] { j.type, j.axis, j.origin, j.range, root });
        }

        public static string Build(string folder)
        {
            folder = folder.Replace('\\','/').TrimEnd('/');
            Require(folder.StartsWith("Assets/") && !folder.Split('/').Contains("..")
                && AssetDatabase.IsValidFolder(folder), "Select an asset folder inside Assets.");
            string manifestPath = folder + "/manifest.json";
            if (File.Exists(manifestPath))
            {
                using (var mIn = File.OpenRead(manifestPath))
                {
                    var manifest = (Manifest)new DataContractJsonSerializer(typeof(Manifest)).ReadObject(mIn);
                    if (string.Equals(manifest?.licence, "non-commercial", StringComparison.OrdinalIgnoreCase))
                        Debug.Log(NonCommercialNotice);
                }
            }
            Document doc;
            using (var input = File.OpenRead(folder + "/colliders.json"))
                doc = (Document)new DataContractJsonSerializer(typeof(Document)).ReadObject(input);
            var hulls = doc?.colliders;
            Require(hulls != null && hulls.Length > 0 && hulls.All(h => !string.IsNullOrWhiteSpace(h.name)
                && !h.name.Contains("/")) && hulls.Select(h=>h.name).Distinct().Count()==hulls.Length,
                "Expected unique named convex hulls in colliders.json.");
            var visuals = doc.renderNodes ?? hulls.GroupBy(h => h.PartName).Select(g => g.First()).ToArray();
            Require(visuals.Length > 0 && visuals.All(h => !string.IsNullOrWhiteSpace(h.PartName)
                && !h.PartName.Contains("/")) && visuals.Select(h => h.PartName).Distinct().Count() == visuals.Length,
                "Expected distinct render nodes in colliders.json.");
            var scene = EditorSceneManager.NewPreviewScene();
            var meshes = new List<Mesh>();
            try
            {
                var root = new GameObject(Path.GetFileName(folder));
                SceneManager.MoveGameObjectToScene(root,scene);
                var parts = new Dictionary<string,Transform>();
                var primaryHulls = new Dictionary<string,Hull>();
                var partNames = new List<string>();
                // Render nodes and convex hulls have independent counts. A static group can
                // share a hull while every visible member keeps its own pivot and LOD.
                foreach (var item in visuals)
                {
                    var pname = item.PartName;
                    var part = new GameObject(pname);
                    part.transform.SetParent(root.transform, false);
                    parts.Add(pname, part.transform);
                    primaryHulls.Add(pname, item);
                    partNames.Add(pname);
                }
                foreach (var hull in hulls)
                {
                    Require(parts.TryGetValue(hull.PartName, out var partTransform),
                        "Unknown collider owner " + hull.PartName);
                    var mesh = CollisionMesh(hull);
                    meshes.Add(mesh);
                    var collider = partTransform.gameObject.AddComponent<MeshCollider>();
                    collider.convex = true;
                    collider.sharedMesh = mesh;
                }
                var lods = new LOD[3];
                for (int i=0; i<3; ++i)
                {
                    var path = folder + "/lod" + i + ".glb";
                    var model = AssetDatabase.LoadAssetAtPath<GameObject>(path);
                    Require(model != null, "Cannot load " + path + ". Install glTFast and check GLB import errors.");
                    var source = Object.Instantiate(model, root.transform, false);
                    var renderers = source.GetComponentsInChildren<MeshRenderer>(true);
                    Require(renderers.Length > 0, "No static mesh renderers in " + path);
                    // Resolve the whole hierarchy before moving any of its children.
                    var imported = source.GetComponentsInChildren<Transform>(true).ToLookup(t => t.name);
                    foreach (var pname in partNames)
                    {
                        var primaryHull = primaryHulls[pname];
                        // glTFast collapses a sole mesh into the root. Extra renderers for
                        // different vertex layouts stay underneath their original part.
                        var t = partNames.Count == 1 && source.GetComponent<MeshFilter>()
                            ? source.transform : imported[pname].SingleOrDefault();
                        Require(t != null && t.GetComponentInChildren<MeshRenderer>(true) != null,
                            "Missing mesh part " + pname + " in " + path);
                        CheckPivot(t, primaryHull, i);
                        var pivot = parts[pname];
                        if (i == 0)
                        {
                            pivot.SetPositionAndRotation(t.position,t.rotation);
                            pivot.localScale = t.lossyScale;
                        }
                        t.SetParent(pivot,false);
                        t.localPosition = Vector3.zero;
                        t.localRotation = Quaternion.identity;
                        t.localScale = Vector3.one;
                        t.name = "LOD" + i;
                        CheckPivot(t, primaryHull, i);
                    }
                    Require(renderers.All(r => parts.Values.Any(p => r.transform.IsChildOf(p))),
                        "Unexpected mesh outside the listed parts in " + path);
                    if (source.transform.parent == root.transform) Object.DestroyImmediate(source);
                    lods[i] = new LOD(Thresholds[i],renderers);
                }
                AddJoints(folder, root.transform, parts);
                var group = root.AddComponent<LODGroup>();
                group.SetLODs(lods);
                group.RecalculateBounds();
                string output = AssetDatabase.GUIDToAssetPath(AssetDatabase.CreateFolder(folder,"Assembled"));
                Require(!string.IsNullOrEmpty(output), "Cannot create output folder");
                string meshPath = output+"/Collisions.asset";
                AssetDatabase.CreateAsset(meshes[0],meshPath);
                for (int i=1; i<meshes.Count; ++i) AssetDatabase.AddObjectToAsset(meshes[i],meshPath);
                EditorUtility.SetDirty(meshes[0]);
                AssetDatabase.SaveAssetIfDirty(meshes[0]);
                string prefabPath = output+"/"+root.name+".prefab";
                PrefabUtility.SaveAsPrefabAsset(root,prefabPath,out bool saved);
                Require(saved,"Could not save " + prefabPath);
                return prefabPath;
            }
            finally
            {
                EditorSceneManager.ClosePreviewScene(scene);
                foreach(var m in meshes)
                    if (m && !EditorUtility.IsPersistent(m)) Object.DestroyImmediate(m);
            }
        }
    }
}
#endif
