using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace AssetStudio
{
    // Drop-in Editor receiver. A running editor consumes the same inbox as batchmode.
    [InitializeOnLoad]
    public static class AssetBridge
    {
        // `prefab` is a prefab to create. `existing` instead names one an unconfirmed delivery left behind, which is only checked:
        // the project may use or have edited it since. `update` names one whose FBX was replaced by a newer version of the model.
        [Serializable] public class Job { public string model; public string prefab; public string existing; public string update; public string[] colliders;
            public int editorPid; public bool sceneRequest; public string sceneKey; public string expectedGuid;
            // Clips with a role, as in core_daemon/character_set.py read_states, and those of the version this one replaces.
            public State[] states; public State[] previous;
            // What the FBX is shown with, and the folders those materials came in.
            public Surface[] materials; public string[] folders; }
        // `name` is a material of the FBX, "" each that no other row names. `material` is the file that stands for it, and `before` the
        // one the version before had, or "".
        [Serializable] public class Surface { public string name; public string material; public string before; }
        [Serializable] public class State { public string clip; public string role; public bool loop; public float duration; public float speed; public float takeoff; public float airtime; }
        internal static readonly System.Collections.Generic.HashSet<string> ImportedColliderNodes = new System.Collections.Generic.HashSet<string>(StringComparer.Ordinal);
        [Serializable] public class Result {
            public string error; public string editorVersion;
            public int editorPid; public bool targetChanged; public string sceneName; public string sceneKey; public bool placed;
            public int objects; public int meshes; public int actions; public int materials; public string guid;
            // The prefab was already there and was checked, not written.
            public bool existingPrefab;
            // The prefab stayed and follows the new FBX.
            public bool updatedPrefab;
            // The scene to try the character in, and clips for which the project's state machine has no place.
            public string playScene; public string[] unplacedClips;
            // The model wears the materials of the job. Those of the FBX that the project shows otherwise, and those without a file.
            public bool dressed; public string[] keptMaterials; public string[] bareMaterials;
        }
        static double nextScan;
        static string Inbox => Path.GetFullPath("Library/AssetStudioBridge");
        static AssetBridge() { if (!Application.isBatchMode) EditorApplication.update += Poll; }
        static void Poll() {
            if (EditorApplication.timeSinceStartup < nextScan || EditorApplication.isCompiling || EditorApplication.isUpdating) return;
            nextScan = EditorApplication.timeSinceStartup + 0.6;
            if (!Directory.Exists(Inbox)) return;
            foreach (var file in Directory.GetFiles(Inbox, "*.job")) Process(file);
            foreach (var file in Directory.GetFiles(Inbox, "*.live")) Process(file);
        }
        public static void ImportFromQueue() {
            var file = Environment.GetEnvironmentVariable("ASSETSTUDIO_UNITY_JOB");
            if (String.IsNullOrEmpty(file) || !File.Exists(file)) throw new InvalidOperationException("Missing import request");
            Process(file);
        }
        static bool Any(Surface[] surfaces) { return surfaces != null && surfaces.Length > 0; }

        // Says in the settings of the FBX which file each of its materials is. Where somebody chose another one, theirs stays.
        static bool Dress(ModelImporter importer, Job job, Result result) {
            if (!Any(job.materials)) return false;
            foreach (var folder in job.folders) AssetDatabase.ImportAsset(folder, ImportAssetOptions.ImportRecursive | ImportAssetOptions.ForceSynchronousImport);
            var chosen = importer.GetExternalObjectMap().Where(row => row.Key.type == typeof(Material) && row.Value != null).ToDictionary(row => row.Key.name, row => row.Value);
            var inside = AssetDatabase.LoadAllAssetsAtPath(job.model).OfType<Material>().Select(m => m.name).Union(chosen.Keys).Except(job.materials.Select(s => s.name)).ToArray();
            var kept = new List<string>();
            bool changed = false;
            foreach (var surface in job.materials) {
                var material = AssetDatabase.LoadAssetAtPath<Material>(surface.material);
                if (material == null) throw new InvalidDataException("Cannot load " + surface.material);
                foreach (var name in surface.name == "" ? inside : new[] { surface.name }) {
                    if (chosen.TryGetValue(name, out var now)) {
                        if (now == material) continue;
                        if (AssetDatabase.GetAssetPath(now) != surface.before) { kept.Add(name); continue; }
                    }
                    importer.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), name), material);
                    changed = true;
                }
            }
            result.dressed = true;
            result.keptMaterials = kept.ToArray();
            return changed;
        }

        static ModelImporter ImporterOf(string model) {
            return AssetImporter.GetAtPath(model) as ModelImporter ?? throw new InvalidDataException("Missing FBX ModelImporter");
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
        static void UpdatePrefab(Job job, Result result) {
            if (!File.Exists(job.update)) throw new FileNotFoundException("Missing prefab " + job.update);
            AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);
            if (Dress(ImporterOf(job.model), job, result)) ImporterOf(job.model).SaveAndReimport();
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
        const float Fade = 0.15f;
        static readonly string[] Blended = { "idle", "walk", "run" };
        static readonly string[] Interrupts = { "hit", "death" };
        static bool Any(State[] states) { return states != null && states.Length > 0; }
        static State Before(Job job, string clip) { return job.previous == null ? null : job.previous.FirstOrDefault(s => s.clip == clip); }
        static Type CharacterType() {
            return AppDomain.CurrentDomain.GetAssemblies().Select(a => a.GetType("AssetStudioCharacter")).FirstOrDefault(t => t != null && typeof(MonoBehaviour).IsAssignableFrom(t));
        }

        // Names the takes after their clips and loops those that loop. A clip the project renamed or cut stays as it is.
        // Returns the clip each state plays.
        static Dictionary<string, AnimationClip> ConfigureClips(Job job) {
            var importer = (ModelImporter)AssetImporter.GetAtPath(job.model);
            var takes = importer.defaultClipAnimations;
            var rates = importer.importedTakeInfos.ToDictionary(t => t.name, t => t.sampleRate);
            var list = new List<ModelImporterClipAnimation>(importer.clipAnimations.Length > 0 ? importer.clipAnimations : takes);
            var names = new Dictionary<string, string>();
            bool changed = false;
            foreach (var state in job.states) {
                // Blender names a take "<armature>|<clip>"; clip names have no bar in them.
                var take = takes.SingleOrDefault(t => t.takeName.Substring(t.takeName.LastIndexOf('|') + 1) == state.clip);
                if (take == null) throw new InvalidDataException("The FBX has no single take for " + state.clip);
                if (!list.Any(c => c.takeName == take.takeName)) list.Add(take);
                var before = Before(job, state.clip);
                foreach (var clip in list.Where(c => c.takeName == take.takeName)) {
                    if (before == null && clip.name == take.name) {
                        clip.name = state.clip;
                        clip.loopTime = state.loop;
                        changed = true;
                    } else if (before != null && (clip.firstFrame != take.firstFrame || clip.lastFrame != take.lastFrame)
                               && Mathf.Abs((clip.lastFrame - clip.firstFrame) / rates[take.takeName] - before.duration) < 1.5f / rates[take.takeName]) {
                        clip.firstFrame = take.firstFrame;  // it was the whole take, and still is
                        clip.lastFrame = take.lastFrame;
                        changed = true;
                    }
                    if (!names.ContainsKey(state.clip)) names[state.clip] = clip.name;
                }
            }
            if (changed) {
                importer.clipAnimations = list.ToArray();
                importer.SaveAndReimport();
            }
            var clips = AssetDatabase.LoadAllAssetsAtPath(job.model).OfType<AnimationClip>().Where(c => !c.name.StartsWith("__preview__")).ToArray();
            return names.ToDictionary(n => n.Key, n => clips.FirstOrDefault(c => c.name == n.Value) ?? throw new InvalidDataException("The FBX has no clip " + n.Value));
        }

        static AnimatorState Find(AnimatorStateMachine machine, string name) { return machine.states.Select(s => s.state).FirstOrDefault(s => s.name == name); }

        static void Link(AnimatorState from, AnimatorState to, string trigger, AnimationClip ending) {
            var link = from.AddTransition(to);
            link.hasFixedDuration = true;
            link.duration = Fade;
            link.hasExitTime = trigger == null;
            if (trigger != null) link.AddCondition(AnimatorConditionMode.If, 0, trigger);
            else link.exitTime = Mathf.Max(0f, 1f - Fade / Mathf.Max(ending.length, Fade));
        }

        // Adds the clips the version before did not have. A speed changes when it still is what that version gave it.
        static void ExtendMachine(AnimatorController controller, Job job, Dictionary<string, AnimationClip> clips, List<string> unplaced) {
            var machine = controller.layers[0].stateMachine;
            bool first = !Any(job.previous);
            int row = 0;
            foreach (var state in job.states) {
                var before = Before(job, state.clip);
                if (Array.IndexOf(Blended, state.role) >= 0) {
                    BlendTree tree;
                    if (first && Find(machine, "locomotion") == null) {
                        if (!controller.parameters.Any(p => p.name == "speed")) controller.AddParameter("speed", AnimatorControllerParameterType.Float);
                        machine.defaultState = controller.CreateBlendTreeInController("locomotion", out tree);
                        tree.name = "locomotion";
                        tree.blendParameter = "speed";
                        tree.useAutomaticThresholds = false;
                    }
                    var locomotion = Find(machine, "locomotion");
                    tree = locomotion == null ? null : locomotion.motion as BlendTree;
                    if (tree == null) { if (before == null) unplaced.Add(state.clip); continue; }
                    if (before == null) {
                        tree.AddChild(clips[state.clip], state.speed);
                        tree.children = tree.children.OrderBy(c => c.threshold).ToArray();
                    } else if (before.speed != state.speed) {
                        var children = tree.children;
                        for (int i = 0; i < children.Length; i++)
                            if (children[i].motion == clips[state.clip] && Mathf.Approximately(children[i].threshold, before.speed)) children[i].threshold = state.speed;
                        tree.children = children.OrderBy(c => c.threshold).ToArray();
                    }
                    EditorUtility.SetDirty(tree);
                    continue;
                }
                row++;
                if (before != null) continue;
                if (Find(machine, state.clip) != null || controller.parameters.Any(p => p.name == state.clip)) { unplaced.Add(state.clip); continue; }
                controller.AddParameter(state.clip, AnimatorControllerParameterType.Trigger);
                var others = machine.states.Select(s => s.state).ToArray();
                var added = machine.AddState(state.clip, new Vector3(620, 60 * row - 60, 0));
                added.motion = clips[state.clip];
                foreach (var other in others) {
                    if (other.name == "locomotion") {
                        Link(other, added, state.clip, null);
                        if (state.role != "death") Link(added, other, null, clips[state.clip]);
                    } else if (Array.IndexOf(Interrupts, state.role) >= 0) {
                        if (other.name != "death") Link(other, added, state.clip, null);
                    } else if (Array.IndexOf(Interrupts, other.name) >= 0) Link(added, other, other.name, null);
                }
            }
            EditorUtility.SetDirty(controller);
        }

        static void Set(SerializedObject target, string name, float value, float before, bool first) {
            var field = target.FindProperty(name);
            if (field != null && (first || Mathf.Approximately(field.floatValue, before))) field.floatValue = value;
        }

        // The numbers and move names the script needs. On an update those the project changed stay.
        static void FillCharacter(Component character, Job job) {
            var target = new SerializedObject(character);
            bool first = !Any(job.previous);
            Func<State[], string, Func<State, float>, float> read = (states, role, of) => states == null ? 0 : states.Where(s => s.role == role).Select(of).FirstOrDefault();
            Set(target, "walkSpeed", read(job.states, "walk", s => s.speed), read(job.previous, "walk", s => s.speed), first);
            Set(target, "runSpeed", read(job.states, "run", s => s.speed), read(job.previous, "run", s => s.speed), first);
            Set(target, "takeoff", read(job.states, "jump", s => s.takeoff), read(job.previous, "jump", s => s.takeoff), first);
            Set(target, "airtime", read(job.states, "jump", s => s.airtime), read(job.previous, "jump", s => s.airtime), first);
            var actions = target.FindProperty("actions");
            if (actions != null) {
                foreach (var state in job.states.Where(s => Array.IndexOf(Blended, s.role) < 0 && Before(job, s.clip) == null)) {
                    actions.InsertArrayElementAtIndex(actions.arraySize);
                    actions.GetArrayElementAtIndex(actions.arraySize - 1).stringValue = state.clip;
                }
            }
            target.ApplyModifiedPropertiesWithoutUndo();
        }

        // Of the vertices as they stand. The bounds of a skinned renderer leave room for its animations.
        static Bounds MeshBounds(GameObject root) {
            var points = new List<Vector3>();
            foreach (var part in root.GetComponentsInChildren<MeshFilter>(true))
                if (part.sharedMesh != null) points.AddRange(part.sharedMesh.vertices.Select(part.transform.TransformPoint));
            foreach (var skin in root.GetComponentsInChildren<SkinnedMeshRenderer>(true)) {
                var baked = new Mesh();
                skin.BakeMesh(baked, true);
                points.AddRange(baked.vertices.Select(skin.transform.TransformPoint));
                UnityEngine.Object.DestroyImmediate(baked);
            }
            if (points.Count == 0) throw new InvalidDataException("The model has no mesh");
            var box = new Bounds(points[0], Vector3.zero);
            foreach (var point in points) box.Encapsulate(point);
            return box;
        }

        static void MakeCharacter(Job job, string folder, AnimatorController controller) {
            var root = new GameObject("Character");
            try {
                var model = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(folder + "model.prefab"), root.transform);
                var animator = model.GetComponentInChildren<Animator>();
                if (animator == null) animator = model.AddComponent<Animator>();
                animator.runtimeAnimatorController = controller;
                animator.applyRootMotion = false;
                var box = MeshBounds(model);
                var body = root.AddComponent<CharacterController>();
                body.height = Mathf.Max(box.size.y, 0.1f);
                body.radius = body.height * 0.17f;
                body.skinWidth = body.radius * 0.1f;
                body.stepOffset = body.height * 0.15f;
                body.center = new Vector3(0, box.min.y + body.height / 2f + body.skinWidth, 0);
                FillCharacter(root.AddComponent(CharacterType()), job);
                PrefabUtility.SaveAsPrefabAsset(root, folder + "character.prefab", out bool saved);
                if (!saved) throw new InvalidDataException("character.prefab could not be saved");
            } finally { UnityEngine.Object.DestroyImmediate(root); }
        }

        static void Block(Scene scene, string name, Vector3 size, Vector3 at, Color colour) {
            var block = GameObject.CreatePrimitive(PrimitiveType.Cube);
            block.name = name;
            block.transform.position = at;
            block.transform.localScale = size;
            var paint = block.GetComponent<Renderer>();
            paint.sharedMaterial = new Material(paint.sharedMaterial) { name = name, color = colour };  // saved in the scene
            SceneManager.MoveGameObjectToScene(block, scene);
        }

        // An untitled scene cannot stay open next to a new one.
        static bool UntitledOpen() { return Enumerable.Range(0, SceneManager.sceneCount).Any(i => SceneManager.GetSceneAt(i).path == ""); }
        static bool UntitledDirty() { return Enumerable.Range(0, SceneManager.sceneCount).Select(SceneManager.GetSceneAt).Any(s => s.path == "" && s.isDirty); }

        static void MakeStage(string folder) {
            bool alone = UntitledOpen();
            var active = SceneManager.GetActiveScene();
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, alone ? NewSceneMode.Single : NewSceneMode.Additive);
            try {
                var character = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(folder + "character.prefab"), scene);
                float tall = character.GetComponent<CharacterController>().height;
                // Something to walk past and jump on, in the size of the character.
                Block(scene, "Floor", new Vector3(40, 1, 40) * tall, new Vector3(0, -0.5f, 0) * tall, new Color(0.3f, 0.33f, 0.38f));
                for (int i = 0; i < 6; i++) {
                    int row = i / 2 + 1;
                    Block(scene, "Step" + (i + 1), new Vector3(1, 0.12f * row, 1) * tall, new Vector3(i % 2 == 0 ? 1.6f : -1.6f, 0.06f * row, 1.5f * row) * tall, new Color(0.6f, 0.42f, 0.2f));
                }
                var sun = new GameObject("Sun").AddComponent<Light>();
                sun.type = LightType.Directional;
                sun.shadows = LightShadows.Soft;
                sun.transform.rotation = Quaternion.Euler(50, -35, 0);
                SceneManager.MoveGameObjectToScene(sun.gameObject, scene);
                // The root does not turn, only the model does, so a camera below it follows without a script.
                var camera = new GameObject("Main Camera").AddComponent<Camera>();
                camera.tag = "MainCamera";
                camera.transform.SetParent(character.transform, false);
                camera.transform.localPosition = new Vector3(0, 1.5f, -2.6f) * tall;
                camera.transform.localRotation = Quaternion.Euler(20, 0, 0);
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(0.62f, 0.7f, 0.8f);
                var shown = new SerializedObject(character.GetComponent(CharacterType()));
                var keys = shown.FindProperty("showKeys");
                if (keys != null) { keys.boolValue = true; shown.ApplyModifiedPropertiesWithoutUndo(); }
                if (!EditorSceneManager.SaveScene(scene, folder + "play.unity")) throw new InvalidDataException("play.unity could not be saved");
            } finally {
                if (alone) EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
                else { SceneManager.SetActiveScene(active); EditorSceneManager.CloseScene(scene, true); }
            }
        }

        // State machine, character and a scene to try it in. What a first delivery made is the project's from then on: an update
        // only extends the state machine and the numbers on the character, and leaves out what the project removed.
        static void BuildCharacter(Job job, Result result) {
            string folder = job.model.Substring(0, job.model.Length - "model.fbx".Length);
            string machine = folder + "states.controller", prefab = folder + "character.prefab", stage = folder + "play.unity";
            bool first = !Any(job.previous);
            var clips = ConfigureClips(job);
            var unplaced = new List<string>();
            var made = new List<string>();
            try {
                if (File.Exists(machine) ? !first : first) {
                    if (first) made.Add(machine);
                    var controller = first ? AnimatorController.CreateAnimatorControllerAtPath(machine) : AssetDatabase.LoadAssetAtPath<AnimatorController>(machine);
                    if (controller == null) throw new InvalidDataException("Cannot load " + machine);
                    ExtendMachine(controller, job, clips, unplaced);
                    AssetDatabase.SaveAssets();
                }
                if (first && !File.Exists(prefab)) {
                    made.Add(prefab);
                    MakeCharacter(job, folder, AssetDatabase.LoadAssetAtPath<AnimatorController>(machine));
                } else if (!first && File.Exists(prefab)) {
                    var contents = PrefabUtility.LoadPrefabContents(prefab);
                    try {
                        var character = CharacterType() == null ? null : contents.GetComponentInChildren(CharacterType(), true);
                        if (character != null) {
                            FillCharacter(character, job);
                            PrefabUtility.SaveAsPrefabAsset(contents, prefab, out bool saved);
                            if (!saved) throw new InvalidDataException("character.prefab could not be saved");
                        }
                    } finally { PrefabUtility.UnloadPrefabContents(contents); }
                }
                if (first && !File.Exists(stage)) {
                    made.Add(stage);
                    MakeStage(folder);
                }
            } catch {
                foreach (var path in made) AssetDatabase.DeleteAsset(path);
                throw;
            }
            result.playScene = File.Exists(stage) ? "play.unity" : "";
            result.unplacedClips = unplaced.ToArray();
        }

        static void ActiveScene(Job job, Result result) {
            var scene = SceneManager.GetActiveScene();
            if (Application.isBatchMode || EditorApplication.isPlayingOrWillChangePlaymode ||
                !scene.IsValid() || !scene.isLoaded || EditorSceneManager.IsPreviewScene(scene) ||
                PrefabStageUtility.GetCurrentPrefabStage() != null)
                throw new InvalidOperationException("Open a scene in Edit mode before placing the model.");
            result.guid = AssetDatabase.AssetPathToGUID(job.existing);
            if (String.IsNullOrEmpty(result.guid) || result.guid != job.expectedGuid) {
                result.targetChanged = true;
                return;
            }
            result.sceneName = String.IsNullOrEmpty(scene.path) ? scene.name : scene.path;
            result.sceneKey = scene.handle + ":" + scene.path + ":" + result.guid;
            if (String.IsNullOrEmpty(job.sceneKey)) return;
            if (job.sceneKey != result.sceneKey) { result.targetChanged = true; return; }
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(job.existing);
            if (!prefab) throw new InvalidDataException("The exported prefab is no longer available.");
            var placed = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
            if (!placed) throw new InvalidOperationException("Could not place the prefab.");
            try {
                Undo.RegisterCreatedObjectUndo(placed, "Place AssetStudio model");
                Selection.activeGameObject = placed;
                EditorSceneManager.MarkSceneDirty(scene);
                result.placed = true;
            } catch {
                UnityEngine.Object.DestroyImmediate(placed);
                throw;
            }
        }

        static void Process(string file) {
            string claimed = file + ".processing";
            try { File.Move(file, claimed); } catch (IOException) { return; }
            Result result = new Result { editorVersion = Application.unityVersion };
            GameObject instance = null;
            try {
                var job = JsonUtility.FromJson<Job>(File.ReadAllText(claimed));
                using (var editor = System.Diagnostics.Process.GetCurrentProcess()) result.editorPid = editor.Id;
                if (file.EndsWith(".live", StringComparison.Ordinal) &&
                    (job.editorPid != result.editorPid || Application.isBatchMode)) {
                    result.targetChanged = true;
                    throw new InvalidOperationException("The selected Unity editor is no longer available.");
                }
                // Jobs may only write a prefab next to the managed FBX.
                if (!System.Text.RegularExpressions.Regex.IsMatch(job.model ?? "", @"^Assets/AssetStudioAssets/(?!\.)[^/\\]+/model\.fbx$")
                    || job.model.Substring(0, job.model.Length - 9) + "model.prefab" != (job.prefab ?? "") + (job.existing ?? "") + (job.update ?? ""))
                    throw new InvalidDataException("Invalid managed model path");
                if (job.sceneRequest) {
                    if (job.editorPid != result.editorPid || String.IsNullOrEmpty(job.existing))
                        throw new InvalidDataException("Scene placement needs a selected editor and exported prefab.");
                    ActiveScene(job, result);
                } else {
                result.existingPrefab = !string.IsNullOrEmpty(job.existing);
                result.updatedPrefab = !string.IsNullOrEmpty(job.update);
                if (Any(job.states) && !Any(job.previous)) {
                    if (CharacterType() == null) {
                        AssetDatabase.Refresh();
                        if (EditorApplication.isCompiling) {  // the script came with this delivery; continue once it is loaded
                            File.Move(claimed, file);
                            return;
                        }
                        throw new InvalidDataException("AssetStudioCharacter.cs is not compiled. Check the Console for script errors");
                    }
                    if (UntitledDirty()) throw new InvalidOperationException("Save the open untitled scene first");
                }
                string prefabPath = result.updatedPrefab ? job.update : result.existingPrefab ? job.existing : job.prefab;
                if (result.updatedPrefab) {
                    UpdatePrefab(job, result);
                } else if (result.existingPrefab) {
                    AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport);
                    if (Dress(ImporterOf(job.model), job, result)) ImporterOf(job.model).SaveAndReimport();
                    AssetDatabase.ImportAsset(prefabPath, ImportAssetOptions.ForceSynchronousImport);
                } else {
                    if (File.Exists(prefabPath)) throw new IOException("Existing prefab " + prefabPath);
                    ImportedColliderNodes.Clear();
                    AssetDatabase.ImportAsset(job.model, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);
                    var importer = ImporterOf(job.model);
                    bool needsReimport = Dress(importer, job, result);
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
                if (Any(job.states)) BuildCharacter(job, result);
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
                var inside = AssetDatabase.LoadAllAssetsAtPath(job.model);
                result.actions = inside.OfType<AnimationClip>().Count(clip => !clip.name.StartsWith("__preview__"));
                result.bareMaterials = inside.OfType<Material>().Select(m => m.name).ToArray();
                result.meshes = verified.GetComponentsInChildren<MeshFilter>(true).Length
                    + verified.GetComponentsInChildren<SkinnedMeshRenderer>(true).Length;
                }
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
