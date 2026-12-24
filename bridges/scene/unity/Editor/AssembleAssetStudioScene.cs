using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace AssetStudio.Editor
{
    /// <summary>
    /// Builds a Unity scene from an AssetStudio scene bundle that was unpacked into the root of the project: characters
    /// with their clip, effects at their bones, sounds, camera and basic light.
    /// </summary>
    public static class AssembleAssetStudioScene
    {
        // The names of scene_timeline.json. Values the file may leave out carry the same default as in the director.
        [Serializable] class Binding { public string actorId = "", boneName = "", mode = ""; }
        [Serializable] class PointBinding : Binding { public string point = ""; public float[] offset = new float[0]; }
        [Serializable] class Row
        {
            public string id, bundlePath = "", clipName = "", scene = "", quality = "";
            public float x, y, z, rotation, scale = 1, startFrame, speed = 1, intensity = 1, volume = 1;
            public bool loop = true, visible = true, muted;
            public Binding socketBinding = new Binding();
            public PointBinding[] pointBindings = new PointBinding[0];
            public float[] pivot = new float[0];
        }
        // Three numbers of position, four of rotation and one of fov for each frame.
        [Serializable] class View { public float[] position, rotation, fov; public int[] cuts; }
        [Serializable] class Bundle
        {
            public string sceneName, targetEngine;
            public float fps, frames;
            public View camera;
            public Row[] actors, vfxItems, audioClips;
        }

        [MenuItem("Tools/AssetStudio/Assemble Scene Bundle")]
        public static void Assemble()
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            string path = Build();
            Debug.Log("AssetStudio: assembled " + path + ". Press Play to watch it.");
        }

        /// <summary>Builds the scene, saves it next to the files of the bundle and returns its path. Throws when a file or a
        /// name is missing, before anything is saved.</summary>
        public static string Build()
        {
            string manifest = Path.GetFullPath(Path.Combine(Application.dataPath, "../scene_timeline.json"));
            if (!File.Exists(manifest)) throw new FileNotFoundException("AssetStudio: unpack the scene bundle into the root of this project first", manifest);
            var bundle = JsonUtility.FromJson<Bundle>(File.ReadAllText(manifest));
            if (bundle.targetEngine != "unity") throw new InvalidDataException("AssetStudio: this bundle was exported for " + bundle.targetEngine + ", not for unity");
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var root = new GameObject(bundle.sceneName).transform;
            var timeline = root.gameObject.AddComponent<StudioSceneTimeline>();
            timeline.duration = bundle.frames / bundle.fps;
            foreach (var row in bundle.actors)
            {
                var model = (GameObject)PrefabUtility.InstantiatePrefab(Load<GameObject>(row.bundlePath, "Install the package com.unity.cloud.gltfast, which imports GLB files."));
                var holder = Place(row, root, model.transform);
                holder.gameObject.SetActive(row.visible);
                timeline.actors.Add(new StudioSceneTimeline.ActorTrack
                    { model = model, holder = holder, clip = Clip(row, model), start = row.startFrame / bundle.fps, speed = row.speed, loop = row.loop });
            }
            foreach (var row in bundle.vfxItems)
            {
                var effect = ((GameObject)PrefabUtility.InstantiatePrefab(Load<GameObject>(row.scene, "See the console for what stopped its import."))).GetComponent<StudioEffect>();
                effect.autoPlay = false;
                effect.intensity = row.intensity;
                effect.quality = (StudioEffect.Quality)Enum.Parse(typeof(StudioEffect.Quality), row.quality, true);
                timeline.effects.Add(new StudioSceneTimeline.EffectTrack
                {
                    effect = effect, holder = Place(row, root, effect.transform),
                    socket = row.socketBinding.actorId == "" ? null : Socket(row.socketBinding, row.id, bundle, timeline),
                    points = row.pointBindings.Select(p => new StudioSceneTimeline.OutsidePoint
                    {
                        name = p.point, source = Socket(p, row.id + ", " + p.point, bundle, timeline),
                        offset = p.offset.Length == 3 ? Flip(p.offset[0], p.offset[1], p.offset[2]) : Vector3.zero,
                    }).ToList(),
                    offset = Flip(row.x, row.y, row.z), detachAtStart = row.socketBinding.mode == "detach_at_start", start = row.startFrame / bundle.fps, visible = row.visible,
                });
            }
            foreach (var row in bundle.audioClips)
            {
                var source = new GameObject(row.id).AddComponent<AudioSource>();
                source.transform.SetParent(root, false);
                source.clip = Load<AudioClip>(row.bundlePath, "The module com.unity.modules.audio has to be enabled.");
                source.volume = row.volume;
                if (row.volume > 1) Debug.LogWarning("AssetStudio: " + row.id + " plays at volume 1 instead of " + row.volume + ", the most an AudioSource gives.");
                source.mute = row.muted;
                source.playOnAwake = false;
                timeline.cues.Add(new StudioSceneTimeline.AudioTrack { source = source, start = row.startFrame / bundle.fps });
            }
            timeline.view = Lights(root);
            timeline.shots = Shots(bundle);
            timeline.EvaluateAt(0);
            string path = FolderOf(bundle) + "/" + bundle.sceneName + ".unity";
            if (!EditorSceneManager.SaveScene(scene, path)) throw new IOException("AssetStudio: cannot save " + path);
            return path;
        }

        // Next to the models and sounds; a scene of effects alone lies where those would be.
        static string FolderOf(Bundle bundle)
        {
            string folder = "Assets/AssetStudioScenes/" + bundle.sceneName;
            Directory.CreateDirectory(Path.Combine(Application.dataPath, "..", folder));
            AssetDatabase.Refresh();
            return folder;
        }

        static T Load<T>(string path, string hint) where T : UnityEngine.Object
        {
            var asset = AssetDatabase.LoadAssetAtPath<T>(path);
            if (!asset) throw new FileNotFoundException("AssetStudio: cannot load " + path + ". " + hint, path);
            return asset;
        }

        // The scene file is right-handed. Models are imported with x mirrored, and so is the rest of the scene.
        static Vector3 Flip(float x, float y, float z) { return new Vector3(-x, y, z); }

        static Transform Place(Row row, Transform root, Transform thing)
        {
            var holder = new GameObject(row.id).transform;
            holder.SetParent(root, false);
            holder.localPosition = Flip(row.x, row.y, row.z);
            holder.localRotation = Quaternion.Euler(0, -row.rotation, 0);
            holder.localScale = Vector3.one * row.scale;
            if (row.pivot.Length == 3)
            {
                // The point of the model that stands at the place of the actor.
                var middle = new GameObject("Pivot").transform;
                middle.SetParent(holder, false);
                middle.localPosition = -Flip(row.pivot[0], row.pivot[1], row.pivot[2]);
                thing.SetParent(middle, false);
            }
            else thing.SetParent(holder, false);
            return holder;
        }

        static StudioSceneTimeline.CameraTrack Shots(Bundle bundle)
        {
            var view = bundle.camera;
            int count = view.fov.Length;
            var track = new StudioSceneTimeline.CameraTrack { fps = bundle.fps, at = new Vector3[count], turn = new Quaternion[count], fov = view.fov, cuts = view.cuts };
            for (int i = 0; i < count; ++i)
            {
                track.at[i] = Flip(view.position[3 * i], view.position[3 * i + 1], view.position[3 * i + 2]);
                // The camera of the file looks along its -z, the one of Unity along z.
                var turn = new Quaternion(view.rotation[4 * i], view.rotation[4 * i + 1], view.rotation[4 * i + 2], view.rotation[4 * i + 3]);
                Vector3 ahead = turn * Vector3.back, up = turn * Vector3.up;
                track.turn[i] = Quaternion.LookRotation(Flip(ahead.x, ahead.y, ahead.z), Flip(up.x, up.y, up.z));
            }
            return track;
        }

        static AnimationClip Clip(Row row, GameObject model)
        {
            if (row.clipName == "") return null;
            var clips = AssetDatabase.LoadAllAssetsAtPath(row.bundlePath).OfType<AnimationClip>().ToArray();
            var clip = clips.FirstOrDefault(c => c.name == row.clipName);
            if (!clip) throw new InvalidDataException("AssetStudio: " + row.bundlePath + " has no clip " + row.clipName + ", only: " + string.Join(", ", clips.Select(c => c.name)));
            if (!clip.legacy && !model.GetComponent<Animator>()) model.AddComponent<Animator>();
            return clip;
        }

        static Transform Socket(Binding binding, string wantedBy, Bundle bundle, StudioSceneTimeline timeline)
        {
            int index = Array.FindIndex(bundle.actors, a => a.id == binding.actorId);
            if (index < 0) throw new InvalidDataException("AssetStudio: missing actor " + binding.actorId + " for " + wantedBy);
            var model = timeline.actors[index].model.transform;
            // "Root" is the actor itself.
            if (binding.boneName == "Root") return timeline.actors[index].holder;
            var found = model.GetComponentsInChildren<Transform>(true).Where(t => t.name == binding.boneName).ToArray();
            if (found.Length != 1) throw new InvalidDataException("AssetStudio: actor " + binding.actorId + " has " + found.Length + " bones named " + binding.boneName);
            return found[0];
        }

        static Camera Lights(Transform root)
        {
            var key = new GameObject("Key Light").AddComponent<Light>();
            key.transform.SetParent(root, false);
            key.transform.rotation = Quaternion.Euler(52, 212, 0);
            key.type = LightType.Directional;
            key.intensity = 1.2f;
            key.shadows = LightShadows.Soft;
            RenderSettings.sun = key;
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(.42f, .45f, .52f);
            var camera = new GameObject("Camera").AddComponent<Camera>();
            camera.transform.SetParent(root, false);
            camera.tag = "MainCamera";
            camera.gameObject.AddComponent<AudioListener>();
            camera.nearClipPlane = .05f;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(.055f, .068f, .088f);
            return camera;
        }
    }
}
