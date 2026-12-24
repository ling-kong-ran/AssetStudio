using System;
using System.Collections.Generic;
using UnityEngine;

namespace AssetStudio
{
    /// <summary>
    /// Plays a scene of the director: characters, effects and sounds on one clock. Built by Tools, AssetStudio, Assemble
    /// Scene Bundle.
    /// </summary>
    [AddComponentMenu("AssetStudio/Studio Scene Timeline")]
    [DisallowMultipleComponent]
    public sealed class StudioSceneTimeline : MonoBehaviour
    {
        [Serializable] public sealed class ActorTrack
        {
            public GameObject model;
            [Tooltip("What puts the model at its place.")] public Transform holder;
            public AnimationClip clip;
            public float start, speed = 1;
            public bool loop = true;
        }
        [Serializable] public sealed class OutsidePoint
        {
            [Tooltip("A place of the effect that something else moves, as StudioEffect.Points lists them.")]
            public string name;
            public Transform source;
            [Tooltip("In metres along the axes of the source.")]
            public Vector3 offset;
        }
        [Serializable] public sealed class EffectTrack
        {
            public StudioEffect effect;
            public Transform holder;
            [Tooltip("The bone or actor the effect stays at. Empty for an effect with its own place.")]
            public Transform socket;
            [Tooltip("In metres along the axes of the socket.")]
            public Vector3 offset;
            public bool detachAtStart;
            public float start;
            public bool visible = true;
            public List<OutsidePoint> points = new List<OutsidePoint>();
            [NonSerialized] public bool placed;
        }
        [Serializable] public sealed class AudioTrack
        {
            public AudioSource source;
            public float start;
        }

        /// <summary>The camera of every frame. Between two frames it goes over evenly, except where the picture cuts.</summary>
        [Serializable] public sealed class CameraTrack
        {
            public float fps = 30;
            public Vector3[] at = new Vector3[0];
            public Quaternion[] turn = new Quaternion[0];
            [Tooltip("Degrees from bottom to top.")] public float[] fov = new float[0];
            [Tooltip("The frames that begin a new shot at once.")] public int[] cuts = new int[0];
        }

        [Tooltip("Seconds until the scene starts again.")] public float duration = 6;
        public Camera view;
        public CameraTrack shots = new CameraTrack();
        public List<ActorTrack> actors = new List<ActorTrack>();
        public List<EffectTrack> effects = new List<EffectTrack>();
        public List<AudioTrack> cues = new List<AudioTrack>();

        public float Elapsed { get; private set; }

        /// <summary>Shows the scene as it is some seconds after its start. Sounds only start while the scene plays.</summary>
        public void EvaluateAt(float seconds)
        {
            Elapsed = seconds;
            Pose(seconds);
            bool moved = false;
            foreach (var track in effects)
            {
                if (seconds < track.start) track.placed = false;
                if (!track.socket || (track.detachAtStart && track.placed)) continue;
                if (track.detachAtStart && seconds > track.start)
                {
                    // It stays where the bone was when the effect began, also after a jump.
                    Pose(track.start);
                    moved = true;
                }
                else if (moved)
                {
                    Pose(seconds);
                    moved = false;
                }
                track.holder.position = track.socket.position + track.socket.rotation * track.offset;
                track.placed = seconds >= track.start;
            }
            if (moved) Pose(seconds);
            var shake = Vector4.zero;
            if (view) Look(seconds);
            foreach (var track in effects)
            {
                bool shown = track.visible && seconds >= track.start;
                track.holder.gameObject.SetActive(shown);
                if (!shown) continue;
                foreach (var point in track.points)
                    if (point.source) track.effect.SetPoint(point.name, point.source.position + point.source.rotation * point.offset);
                // Effects are drawn at 30 frames a second whatever the rate of the scene.
                track.effect.Seek((seconds - track.start) * 30);
                if (view) shake += track.effect.CameraShake(view.transform.position);
            }
            if (!view) return;
            view.transform.Translate(shake, Space.Self);
            view.transform.Rotate(0, 0, shake.w, Space.Self);
        }

        void Look(float seconds)
        {
            int last = shots.at.Length - 1;
            if (last < 0) return;
            float at = Mathf.Clamp(seconds * shots.fps + 0.0001f, 0, last);
            int frame = (int)at, next = Mathf.Min(frame + 1, last);
            float share = Array.IndexOf(shots.cuts, next) < 0 ? at - frame : 0;
            view.transform.SetLocalPositionAndRotation(Vector3.Lerp(shots.at[frame], shots.at[next], share), Quaternion.Slerp(shots.turn[frame], shots.turn[next], share));
            view.fieldOfView = Mathf.Lerp(shots.fov[frame], shots.fov[next], share);
        }

        void Pose(float seconds)
        {
            foreach (var track in actors)
            {
                if (!track.clip) continue;
                float at = Mathf.Max(0, seconds - track.start) * track.speed;
                track.clip.SampleAnimation(track.model, track.loop && track.clip.length > 0 ? at % track.clip.length : Mathf.Min(at, track.clip.length));
            }
        }

        void Sound(float from, float to)
        {
            foreach (var cue in cues)
                if (cue.start >= from && cue.start < to) cue.source.Play();
        }

        void Start()
        {
            Elapsed = 0;
            EvaluateAt(0);
        }

        // Late, so that an Animator on a character does not pose it again afterwards.
        void LateUpdate()
        {
            float from = Elapsed, to = from + Time.deltaTime;
            Sound(from, Mathf.Min(to, duration));
            if (to >= duration)
            {
                to = duration > 0 ? to % duration : 0;
                foreach (var cue in cues) cue.source.Stop();
                foreach (var track in effects) track.placed = false;
                Sound(0, to);
            }
            EvaluateAt(to);
        }
    }
}
