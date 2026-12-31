using System;
using UnityEngine;
using UnityEngine.Playables;
using UnityEngine.Timeline;
#if ENABLE_INPUT_SYSTEM && ASSETSTUDIO_INPUT
using UnityEngine.InputSystem;
#endif

namespace AssetStudio
{
    /// <summary>Plays a scene's explicit bindings using the same assets and frame coordinates as its director.</summary>
    [AddComponentMenu("AssetStudio/Studio Scene Controls")]
    [DisallowMultipleComponent]
    public sealed class StudioSceneControls : MonoBehaviour
    {
        [Serializable] public class Keys { public string forward, backward, left, right; }

        [Serializable] public class Player
        {
            public string actorId;
            public Transform actor;
            public GameObject model;
            public AnimationClip initialPose, idleClip, moveClip;
            public float metresPerSecond, actorStart, actorSpeed;
            public bool actorLoop;
            public Vector3 cameraPosition, cameraTarget;
            public Binding[] actions;

            internal Pose origin;
            internal float cycle;
            internal AnimationClip last;

            internal void Sample(AnimationClip clip, float seconds, bool loop)
            {
                if (!clip) return;
                float t = Mathf.Max(0, seconds);
                if (loop && clip.length > 0) t %= clip.length;
                else t = Mathf.Min(t, clip.length);
                clip.SampleAnimation(model, t);
            }

            internal void Travel(bool moving, float dt)
            {
                var clip = moving ? moveClip : idleClip;
                if (last != clip) cycle = 0;
                last = clip;
                if (clip) Sample(clip, cycle, true);
                else Sample(initialPose, 0, false);
                cycle += dt;
            }
        }

        [Serializable] public class Binding
        {
            public string key;
            public float actionFrom, actionTo, actionSpeed;
            public AnimationClip clip;
            public Effect[] effects;
            public Screen[] interfaces;
            public Sound[] sounds;
        }

        [Serializable] public class Effect
        {
            public GameObject target;
            public float start, end;
            public bool held;
            internal Pose origin;
            internal ITimeControl clock;

            internal void Seek(Player player, float frame, float fps)
            {
                if (frame < start || frame >= end) { Stop(); return; }
                if (clock == null)
                {
                    clock = target.GetComponent<ITimeControl>();
                    if (clock == null) throw new MissingComponentException(target.name + " requires a Timeline effect player.");
                    clock.OnControlTimeStart();
                }
                var turn = player.actor.rotation * Quaternion.Inverse(player.origin.rotation);
                if (!held) target.transform.position = player.actor.position + turn * (origin.position - player.origin.position);
                target.transform.rotation = turn * origin.rotation;
                clock.SetTime((frame - start) / fps);
            }

            internal void Stop()
            {
                if (clock == null) return;
                clock.OnControlTimeStop();
                clock = null;
                target.transform.SetPositionAndRotation(origin.position, origin.rotation);
            }
        }

        [Serializable] public class Screen
        {
            public GameObject target;
            public float start, end;
        }

        [Serializable] public class Sound
        {
            public AudioClip clip;
            public float start, seconds, volume;
            public bool loop;
            internal AudioSource source;
            internal bool started;

            internal void Seek(GameObject parent, float at, float speed)
            {
                if (at < 0 || at >= seconds) { Stop(); return; }
                if (started || (!loop && at >= clip.length)) return;
                if (!source) source = parent.AddComponent<AudioSource>();
                source.playOnAwake = false;
                source.clip = clip;
                source.loop = loop;
                source.pitch = speed;
                source.volume = volume;
                source.time = at % clip.length;
                source.Play();
                started = true;
            }

            internal void Stop()
            {
                if (started && source) source.Stop();
                started = false;
            }
        }

        public bool runOnStart;
        public PlayableDirector director;
        public Transform eye;
        public float fps;
        public string actorId;
        public Keys keys;
        public GameObject[] hud;
        public Player[] players;

        Pose eyeOrigin;
        bool eyeWasOn;
        Player current;
        Binding action;
        float elapsed;

        void OnEnable()
        {
            if (!runOnStart) return;
            director.played += Release;
            eyeOrigin = PoseOf(eye);
            eyeWasOn = eye.gameObject.activeSelf;
            eye.gameObject.SetActive(true);
            foreach (var panel in hud) panel.SetActive(true);
            foreach (var player in players)
            {
                player.origin = PoseOf(player.actor);
                player.cycle = 0;
                foreach (var binding in player.actions)
                    foreach (var effect in binding.effects) effect.origin = PoseOf(effect.target.transform);
            }
            SelectPlayer(actorId);
            Follow();
        }

        static Pose PoseOf(Transform t) => new Pose(t.position, t.rotation);

        public void SelectPlayer(string id)
        {
            var next = Array.Find(players, p => p.actorId == id);
            if (next == null) throw new ArgumentException("Unknown player: " + id, nameof(id));
            StopAction();
            current = next;
            actorId = id;
        }

        // The parent director can still take ownership of the scene at any time.
        void Release(PlayableDirector _) => enabled = false;

        void OnDisable()
        {
            if (director) director.played -= Release;
            if (current == null) return;
            StopAction();
            foreach (var player in players)
                if (player.actor)
                {
                    player.actor.SetPositionAndRotation(player.origin.position, player.origin.rotation);
                    if (player.model) player.Sample(player.initialPose, 0, false);
                }
            foreach (var panel in hud) if (panel) panel.SetActive(false);
            if (eye)
            {
                eye.SetPositionAndRotation(eyeOrigin.position, eyeOrigin.rotation);
                eye.gameObject.SetActive(eyeWasOn);
            }
            current = null;
        }

        void StopAction()
        {
            if (action == null) return;
            foreach (var effect in action.effects) effect.Stop();
            foreach (var screen in action.interfaces) if (screen.target) screen.target.SetActive(false);
            foreach (var sound in action.sounds) sound.Stop();
            action = null;
        }

        void Follow()
        {
            var at = current.actor.position;
            eye.position = at + current.cameraPosition;
            eye.LookAt(at + current.cameraTarget);
        }

        void Update()
        {
            if (current == null) return;
            float dt = Time.deltaTime;
            if (players.Length > 1 && Pressed("Tab", true))
                SelectPlayer(players[(Array.IndexOf(players, current) + 1) % players.Length].actorId);
            if (action != null)
            {
                elapsed += dt * action.actionSpeed;
                if (action.actionFrom + elapsed * fps >= action.actionTo) StopAction();
            }
            if (action == null)
                foreach (var binding in current.actions)
                    if (Pressed(binding.key, true))
                    {
                        action = binding;
                        elapsed = 0;
                        break;
                    }

            foreach (var player in players) if (player != current) player.Travel(false, dt);
            if (action == null)
            {
                var forward = Vector3.ProjectOnPlane(current.cameraTarget - current.cameraPosition, Vector3.up).normalized;
                var side = Vector3.Cross(Vector3.up, forward);
                var direction = (Axis(keys.forward, keys.backward) * forward + Axis(keys.right, keys.left) * side).normalized;
                if (direction != Vector3.zero)
                {
                    current.actor.rotation = Quaternion.LookRotation(direction);
                    current.actor.position += direction * (current.metresPerSecond * dt);
                }
                current.Travel(direction != Vector3.zero, dt);
            }
            else
            {
                float frame = action.actionFrom + elapsed * fps;
                if (action.clip) current.Sample(action.clip, (frame - current.actorStart) / fps * current.actorSpeed, current.actorLoop);
                else current.Travel(false, dt);
                foreach (var effect in action.effects) effect.Seek(current, frame, fps);
                foreach (var screen in action.interfaces) screen.target.SetActive(frame >= screen.start && frame < screen.end);
                foreach (var sound in action.sounds) sound.Seek(gameObject, (frame - sound.start) / fps, action.actionSpeed);
            }
            Follow();
        }

        static int Axis(string positive, string negative) => (Pressed(positive, false) ? 1 : 0) - (Pressed(negative, false) ? 1 : 0);

        // Physical KeyboardEvent.code values in the scene schema, not localized key labels.
        static bool Pressed(string code, bool once)
        {
#if ENABLE_INPUT_SYSTEM && ASSETSTUDIO_INPUT
            var mouse = Mouse.current;
            switch (code)
            {
                case "MouseLeft": return mouse != null && mouse.leftButton.wasPressedThisFrame;
                case "MouseRight": return mouse != null && mouse.rightButton.wasPressedThisFrame;
                case "MouseMiddle": return mouse != null && mouse.middleButton.wasPressedThisFrame;
            }
            var keyboard = Keyboard.current;
            if (keyboard == null) return false;
            Key key;
            switch (code)
            {
                case "Tab": key = Key.Tab; break;
                case "Space": key = Key.Space; break;
                case "ArrowUp": key = Key.UpArrow; break;
                case "ArrowDown": key = Key.DownArrow; break;
                case "ArrowLeft": key = Key.LeftArrow; break;
                case "ArrowRight": key = Key.RightArrow; break;
                default:
                    if (code.Length == 4 && code.StartsWith("Key", StringComparison.Ordinal) && code[3] >= 'A' && code[3] <= 'Z')
                        key = Key.A + (code[3] - 'A');
                    else if (code.Length == 6 && code.StartsWith("Digit", StringComparison.Ordinal) && code[5] >= '0' && code[5] <= '9')
                        key = code[5] == '0' ? Key.Digit0 : Key.Digit1 + (code[5] - '1');
                    else throw new ArgumentException("Unknown key: " + code);
                    break;
            }
            return once ? keyboard[key].wasPressedThisFrame : keyboard[key].isPressed;
#elif ENABLE_LEGACY_INPUT_MANAGER
            KeyCode key;
            switch (code)
            {
                case "Tab": key = KeyCode.Tab; break;
                case "MouseLeft": key = KeyCode.Mouse0; break;
                case "MouseRight": key = KeyCode.Mouse1; break;
                case "MouseMiddle": key = KeyCode.Mouse2; break;
                case "Space": key = KeyCode.Space; break;
                case "ArrowUp": key = KeyCode.UpArrow; break;
                case "ArrowDown": key = KeyCode.DownArrow; break;
                case "ArrowLeft": key = KeyCode.LeftArrow; break;
                case "ArrowRight": key = KeyCode.RightArrow; break;
                default:
                    if (code.Length == 4 && code.StartsWith("Key", StringComparison.Ordinal) && code[3] >= 'A' && code[3] <= 'Z')
                        key = KeyCode.A + (code[3] - 'A');
                    else if (code.Length == 6 && code.StartsWith("Digit", StringComparison.Ordinal) && code[5] >= '0' && code[5] <= '9')
                        key = KeyCode.Alpha0 + (code[5] - '0');
                    else throw new ArgumentException("Unknown key: " + code);
                    break;
            }
            return once ? Input.GetKeyDown(key) : Input.GetKey(key);
#else
            throw new InvalidOperationException("Enable the Input Manager or install and enable the Input System in Player Settings.");
#endif
        }
    }
}
