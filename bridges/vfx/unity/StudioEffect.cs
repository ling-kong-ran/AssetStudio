using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
#if ASSETSTUDIO_TIMELINE
using UnityEngine.Playables;
#endif

namespace AssetStudio
{
    /// <summary>
    /// Replays an AssetStudio effect. Nothing is simulated here: every frame is read from the compiled tables.
    ///
    /// An effect is a row of phases. A phase that plays once goes on by itself; one that loops, such as a flight, waits
    /// for <see cref="Advance"/> or <see cref="TriggerHit"/>.
    /// </summary>
    [AddComponentMenu("AssetStudio/Studio Effect")]
    [DisallowMultipleComponent]
    [ExecuteAlways]
    public sealed class StudioEffect : MonoBehaviour
#if ASSETSTUDIO_TIMELINE
        , UnityEngine.Timeline.ITimeControl
#endif
    {
        public enum Quality { Low, Medium, High }
        internal const int History = 128;

        public event Action<string> PhaseStarted;
        public event Action<string> MarkerReached;
        public event Action Finished;

        [SerializeField] StudioEffectData data;
        public bool autoPlay = true;
        [Min(0), Tooltip("Gameplay radius in metres. The whole effect scales with it; 0 keeps the authored size.")]
        public float radius;
        [Range(0, 5)] public float speed = 1;
        public Color tint = Color.white;
        [Min(0)] public float intensity = 1;
        public Quality quality = Quality.High;
        [Tooltip("The light that shades smoke. Taken from the scene when empty.")]
        public Light keyLight;
        [SerializeField] List<PointSource> points = new List<PointSource>();

        /// <summary>What moves an outside place in this scene, as chosen in the inspector.</summary>
        [Serializable] sealed class PointSource { public string name; public Transform source; }

        /// <summary>Why the effect cannot be shown, empty when it can.</summary>
        public string Problem { get; private set; } = "";
        public bool IsPlaying { get; private set; }
        /// <summary>Frames of the preview that <see cref="Seek"/> shows, 30 for each second.</summary>
        public int PreviewFrames { get { return data ? data.header.total : 0; } }
        public StudioEffectData Data
        {
            get { return data; }
            set { Release(); data = value; }
        }

        sealed class Part
        {
            public int phase;
            public StudioEffectData.Draw draw;
            public MeshRenderer renderer;
            public MaterialPropertyBlock block;
            public Texture3D[] gas;
            public Light[] lamps;
        }
        // A phase on stage: frames since it began, and since it was left, which is -1 while it runs.
        sealed class Running { public int index; public float clock, left = -1; }
        // Where the effect was: seconds ago, and place, turn and size in the space of the shaders.
        struct Moment { public float age, size; public Vector3 at; public Quaternion turn; }
        struct Between { public int a, b; public float f, seconds; }
        // An outside place: what moves it, and where it was, with the way it had come by then.
        sealed class Outside
        {
            public StudioEffectData.Point point;
            public float step;
            public bool follows, bound;
            public Transform source;
            public Vector3 at;
            public readonly List<Spot> past = new List<Spot>();
        }
        struct Spot { public float age, way; public Vector3 at; }

        GameObject stage;
        readonly List<Part> parts = new List<Part>();
        readonly List<Running> running = new List<Running>();
        readonly List<Moment> past = new List<Moment>();
        Texture2D history;
        readonly List<Outside> outside = new List<Outside>();
        Vector4[] places;
        bool settled;
        Vector3 offset; // where the preview is on its way, before turning and scaling
        float sought, fading = -1, fadeFrom = .15f;
        float led = -1; // seconds since it began, as a time line has it; below 0 no time line leads
        Transform hand;
        bool flying;
        Vector3 goal, goalNormal;
        float pace;

        // -------------------------------------------------------------------------------------- what a game calls
        public void Play()
        {
            running.Clear();
            past.Clear();
            foreach (var one in outside) one.past.Clear();
            fading = -1;
            offset = Vector3.zero;
            IsPlaying = Build() && AllBound();
            if (!IsPlaying)
            {
                Show(); // takes a preview off the stage
                return;
            }
            Enter(0, 0);
            Remember(0);
            Show();
        }

        /// <summary>Leaves the running phase and starts the next one. The way a flight becomes an impact.</summary>
        public void Advance()
        {
            if (!IsPlaying || running.Count == 0) return;
            var last = running[running.Count - 1];
            if (last.left >= 0) return;
            last.left = 0;
            if (last.index + 1 < data.header.phases.Length) Enter(last.index + 1, 0);
        }

        /// <summary>Moves the effect to where something was hit and goes on with the next phase there. Up turns along the normal.</summary>
        public void TriggerHit(Vector3 point, Vector3 normal)
        {
            hand = null;
            flying = false;
            transform.position = point;
            var up = normal.normalized;
            if (up != Vector3.zero && (up - Vector3.up).sqrMagnitude > 1e-10f)
            {
                var side = Mathf.Abs(up.x) < .9f ? Vector3.right : Vector3.forward;
                transform.rotation = Quaternion.LookRotation(Vector3.Cross(side, up), up);
            }
            Advance();
        }

        public void TriggerHit(Vector3 point) { TriggerHit(point, Vector3.up); }

        /// <summary>
        /// Sends the effect to a point during its travelling phase and hits there. It flies at the authored speed unless
        /// another is given; a travelling phase that plays once arrives when it ends. To chase something that moves, call
        /// it again with the new point. False when the effect has no phase that travels.
        /// </summary>
        public bool FlyTo(Vector3 point, Vector3 normal, float metresPerSecond = 0)
        {
            if (Build())
                foreach (var phase in data.header.phases)
                    if (Three(phase.travel) != Vector3.zero)
                    {
                        flying = true;
                        goal = point;
                        goalNormal = normal;
                        pace = metresPerSecond;
                        return true;
                    }
            Debug.LogError("StudioEffect: this effect has no phase that travels", this);
            return false;
        }

        /// <summary>Follows an object, such as the bone of a hand, until the effect is moved, stopped or attached elsewhere.</summary>
        public void AttachTo(Transform target)
        {
            hand = target;
            Follow();
        }

        /// <summary>The places outside the effect that it needs before it can play, such as the two ends of a line.</summary>
        public string[] Points { get { return data ? Array.ConvertAll(data.header.points, p => p.name) : new string[0]; } }

        /// <summary>Lets such a place follow an object, such as a bone. The inspector offers the same. False when there is no such place.</summary>
        public bool BindPoint(string point, Transform source)
        {
            var one = Find(point);
            if (one == null) return false;
            one.bound = one.follows = source;
            one.source = source;
            return true;
        }

        /// <summary>Puts such a place somewhere. Call it every frame for one that moves. False when there is no such place.</summary>
        public bool SetPoint(string point, Vector3 position)
        {
            var one = Find(point);
            if (one == null) return false;
            one.bound = true;
            one.follows = false;
            one.at = position;
            return true;
        }

        /// <summary>Fades out what is on stage.</summary>
        public void Cancel(float fadeSeconds = .15f)
        {
            fadeFrom = Mathf.Max(fadeSeconds, .001f);
            fading = fadeFrom;
        }

        public void Stop()
        {
            IsPlaying = false;
            running.Clear();
            Show();
        }

        /// <summary>Ready to be used again by a pool: nothing on stage, nothing remembered.</summary>
        public void ResetForPool()
        {
            Stop();
            past.Clear();
            foreach (var one in outside)
            {
                one.past.Clear();
                one.bound = false;
            }
            hand = null;
            flying = false;
            fading = -1;
            transform.localPosition = Vector3.zero;
            transform.localRotation = Quaternion.identity;
            transform.localScale = Vector3.one;
        }

        /// <summary>
        /// Offset in metres (x right, y up, z forward) and tilt in degrees around z (w) for a camera at this place. The game decides
        /// whether to use it.
        /// </summary>
        public Vector4 CameraShake(Vector3 eye)
        {
            var sum = Vector4.zero;
            if (!data) return sum;
            foreach (var state in running)
                foreach (var draw in data.header.phases[state.index].draws)
                {
                    if (draw.type != "shake" || !At(draw, state, out var at)) continue;
                    var place = Matrix4x4.TRS(Position, transform.rotation, Vector3.one * Size).MultiplyPoint3x4(
                        Flip(new Vector3(Value(draw, at, 0, 4), Value(draw, at, 0, 5), Value(draw, at, 0, 6))));
                    float felt = Mathf.Max(0, 1 - Vector3.Distance(place, eye) / Value(draw, at, 0, 7));
                    sum += new Vector4(Value(draw, at, 0, 0), Value(draw, at, 0, 1), -Value(draw, at, 0, 2), Value(draw, at, 0, 3)) * (felt * felt);
                }
            return sum * Strength;
        }

        /// <summary>
        /// Shows one frame of the preview, where every looping phase runs its number of repeats. For timelines, tools and
        /// pictures. Called frame after frame it remembers where the effect was, like playing does.
        /// </summary>
        public void Seek(float frame)
        {
            IsPlaying = false;
            running.Clear();
            if (!Build()) return;
            var phases = data.header.phases;
            float start = 0;
            for (int i = 0; i < phases.Length; i++)
            {
                float lasts = phases[i].frames * phases[i].repeats, at = frame - start;
                start += lasts;
                if (at < 0) break;
                if (at < lasts || (i == phases.Length - 1 && phases[i].loop)) running.Add(new Running { index = i, clock = at });
                else if (at - lasts <= phases[i].tail) running.Add(new Running { index = i, clock = at, left = at - lasts });
            }
            offset = Travelled(frame);
            float passed = (frame - sought) / data.header.fps;
            sought = frame;
            if (past.Count == 0 || passed < 0 || passed > .25f)
            {
                // A jump: it stood here all the time, apart from what the design travels.
                past.Clear();
                settled = false;
                var now = Now();
                for (int i = 0; i < History; i++)
                {
                    offset = Travelled(frame - i * Step * data.header.fps);
                    past.Add(new Moment { age = i * Step, at = Flip(Position), turn = now.turn, size = now.size });
                }
                offset = Travelled(frame);
                foreach (var one in outside) one.past.Clear();
                passed = 0;
            }
            Remember(passed, frame);
            Show();
        }

#if ASSETSTUDIO_TIMELINE
        // A clip of a Control Track leads the effect: it shows the moment that the time line is at, forward, back and standing still.
        PlayableDirector line; // the one above it, if there is one
        double lineAt;
        bool rests;

        void UnityEngine.Timeline.ITimeControl.OnControlTimeStart()
        {
            line = GetComponentInParent<PlayableDirector>(true);
            rests = false;
        }

        void UnityEngine.Timeline.ITimeControl.SetTime(double time)
        {
            led = Mathf.Max(0, (float)time);
            lineAt = line ? line.time : 0;
#if UNITY_EDITOR
            if (!Application.isPlaying) UnityEditor.EditorApplication.QueuePlayerLoopUpdate();
#endif
        }

        // Unity says the same when the clip is over and when the time line pauses, where the picture has to stand still.
        void UnityEngine.Timeline.ITimeControl.OnControlTimeStop()
        {
            rests = Paused;
            if (!rests) Leave();
        }

        bool Paused { get { return line && line.state == PlayState.Paused && line.playableGraph.IsValid() && line.time == lineAt; } }

        void Leave()
        {
            rests = false;
            led = -1;
            Stop();
        }
#endif

        /// <summary>Goes on by some seconds. Called every frame while playing; tools that keep their own time can call it as well.</summary>
        public void Tick(float seconds)
        {
            if (!IsPlaying) return;
            Follow();
            Fly(seconds);
            Remember(seconds * speed);
            var phases = data.header.phases;
            float step = seconds * speed * data.header.fps;
            for (int i = 0, before = running.Count; i < before; i++)
            {
                var state = running[i];
                var phase = phases[state.index];
                float was = state.clock;
                state.clock += step;
                if (state.left >= 0)
                {
                    state.left += step;
                    continue;
                }
                foreach (var marker in data.header.markers)
                    if (marker.phase == phase.id && Passed(was, state.clock, marker.frame, phase) && MarkerReached != null) MarkerReached(marker.name);
                // A listener may have stopped or started the effect.
                if (i >= running.Count || running[i] != state) return;
                if (phase.loop || state.left >= 0 || state.clock < phase.frames) continue;
                state.left = state.clock - phase.frames;
                if (state.index + 1 < phases.Length) Enter(state.index + 1, state.left);
            }
            for (int i = running.Count - 1; i >= 0; i--)
                if (running[i].left > phases[running[i].index].tail) running.RemoveAt(i);
            if (fading >= 0)
            {
                fading -= seconds;
                if (fading < 0) running.Clear();
            }
            bool over = running.Count == 0;
            if (over) IsPlaying = false;
            Show();
            if (over && Finished != null) Finished();
        }

        /// <summary>Removes everything the effect has put into the scene. It is built again when it is next shown.</summary>
        public void Release()
        {
            IsPlaying = false;
            running.Clear();
            past.Clear();
            settled = false;
            if (stage)
            {
                EffectCameras.Need(parts.Exists(p => NeedsDepth(p.draw)), parts.Exists(p => ShowsScene(p.draw)), -1);
                Discard(stage);
            }
            parts.Clear();
            outside.Clear();
            stage = null;
            if (history) Discard(history);
            history = null;
        }

        // -------------------------------------------------------------------------------------- running
        internal static readonly List<StudioEffect> Enabled = new List<StudioEffect>();

        void OnEnable()
        {
            Enabled.Add(this);
            if (Application.isPlaying && autoPlay) Play();
        }

        // The editor forgets what is on stage when it loads scripts again, but keeps it in the scene.
        void OnDisable()
        {
            Enabled.Remove(this);
            if (Application.isPlaying) Stop();
            else Release();
        }

        void OnDestroy() { Release(); }

        // After animation has moved the bones that effects are attached to.
        void LateUpdate()
        {
#if ASSETSTUDIO_TIMELINE
            if (rests && !Paused) Leave();
#endif
            if (led >= 0 && data)
            {
                Follow();
                Seek(led * data.header.fps);
            }
            else if (Application.isPlaying) Tick(Time.deltaTime);
        }

        static void Discard(UnityEngine.Object thing)
        {
            if (Application.isPlaying) Destroy(thing);
            else DestroyImmediate(thing);
        }

        // The space of an effect is right-handed. This goes from there to Unity and back.
        static Vector3 Flip(Vector3 v) { return new Vector3(-v.x, v.y, v.z); }
        static Quaternion Flip(Quaternion q) { return new Quaternion(q.x, -q.y, -q.z, q.w); }
        static Vector3 Three(float[] v) { return new Vector3(v[0], v[1], v[2]); }

        float Step { get { return data.header.memory / (History - 2); } }
        float Size { get { return Mathf.Abs(transform.lossyScale.x) * (radius > 0 ? radius / data.header.radius : 1); } }
        Vector3 Position { get { return transform.position + transform.rotation * offset * Size; } }
        float Strength { get { return intensity * (fading < 0 ? 1 : Mathf.Clamp01(fading / fadeFrom)); } }

        Moment Now()
        {
            return new Moment { at = Flip(Position), turn = Flip(transform.rotation), size = Size };
        }

        void Enter(int index, float clock)
        {
            running.Add(new Running { index = index, clock = clock });
            if (PhaseStarted != null) PhaseStarted(data.header.phases[index].id);
        }

        // Where the preview is at a frame: phases that travel arrive at the origin when the last phase begins.
        Vector3 Travelled(float frame)
        {
            var sum = Vector3.zero;
            float start = 0;
            foreach (var phase in data.header.phases)
            {
                float lasts = phase.frames * phase.repeats;
                sum -= Three(phase.travel) * Mathf.Clamp(start + lasts - frame, 0, lasts) / data.header.fps;
                start += lasts;
            }
            return Flip(sum);
        }

        void Fly(float seconds)
        {
            if (!flying || running.Count == 0 || running[running.Count - 1].left >= 0) return;
            var state = running[running.Count - 1];
            var phase = data.header.phases[state.index];
            var travel = Flip(Three(phase.travel));
            if (travel == Vector3.zero) return;
            var way = goal - transform.position;
            float rate = pace > 0 ? pace : travel.magnitude * Size;
            if (!phase.loop) rate = way.magnitude / Mathf.Max((phase.frames - state.clock) / data.header.fps, Mathf.Max(seconds, 1e-5f));
            float reach = rate * seconds * speed;
            if (way.magnitude <= reach)
            {
                TriggerHit(goal, goalNormal);
                return;
            }
            var ahead = way.normalized;
            transform.rotation = Quaternion.FromToRotation(travel, ahead);
            transform.position += ahead * reach;
        }

        static bool Passed(float before, float now, float frame, StudioEffectData.Phase phase)
        {
            if (!phase.loop) return before <= frame && now > frame;
            float span = phase.frames;
            return Mathf.Floor((before - frame) / span) < Mathf.Floor((now - frame) / span) || (before == 0 && frame == 0);
        }

        void Follow()
        {
            if (hand) transform.SetPositionAndRotation(hand.position, hand.rotation);
        }

        static bool Same(Moment a, Moment b)
        {
            return a.at == b.at && a.size == b.size && a.turn.x == b.turn.x && a.turn.y == b.turn.y && a.turn.z == b.turn.z && a.turn.w == b.turn.w;
        }

        Outside Find(string point)
        {
            if (Build())
            {
                foreach (var one in outside)
                    if (one.point.name == point) return one;
                Debug.LogError("StudioEffect: this effect has no place '" + point + "', it has " + string.Join(", ", Points), this);
            }
            return null;
        }

        // An object chosen in the inspector counts until the game binds another one.
        bool Bound(Outside one)
        {
            if (one.bound) return true;
            var chosen = points.Find(p => p.name == one.point.name);
            if (chosen == null || !chosen.source) return false;
            one.source = chosen.source;
            return one.bound = one.follows = true;
        }

        bool AllBound()
        {
            Problem = "";
            foreach (var one in outside)
            {
                if (Bound(one)) continue;
                Problem = "nothing is bound to the place '" + one.point.name + "'. Choose an object in the inspector, or call BindPoint or SetPoint before Play";
                Debug.LogError("StudioEffect: " + Problem, this);
                return false;
            }
            return true;
        }

        // Adds where an outside place is now to the way it has come. One whose object is gone stays where it was.
        void Track(Outside one, float seconds)
        {
            var spots = one.past;
            for (int i = 0; i < spots.Count; i++)
            {
                var s = spots[i];
                s.age += seconds;
                spots[i] = s;
            }
            if (one.follows && one.source) one.at = one.source.position;
            var at = Flip(one.at);
            if (spots.Count > 1 && spots[0].at == at && spots[1].at == at)
            {
                var s = spots[0];
                s.age = 0;
                spots[0] = s;
            }
            else spots.Insert(0, new Spot { at = at, way = spots.Count > 0 ? spots[0].way + Vector3.Distance(spots[0].at, at) : 0 });
            while (spots.Count > 3 && spots[spots.Count - 3].age > one.step * (History - 1)) spots.RemoveAt(spots.Count - 1);
        }

        static Vector4 Back(List<Spot> spots, ref int k, float age)
        {
            while (k + 1 < spots.Count && spots[k + 1].age < age) k++;
            Spot a = spots[Mathf.Max(k - 1, 0)], b = spots[k], c = spots[Mathf.Min(k + 1, spots.Count - 1)], d = spots[Mathf.Min(k + 2, spots.Count - 1)];
            float gap = c.age - b.age, f = gap > 0 ? Mathf.Clamp01((age - b.age) / gap) : 0;
            Vector4 at = Smoothly(a.at, b.at, c.at, d.at, b.age - a.age, gap, d.age - c.age, f);
            at.w = Mathf.Lerp(b.way, c.way, f);
            return at;
        }

        // Where an outside place is in the preview. See pointAt in src/vfx/effect.ts.
        Vector4 Previewed(StudioEffectData.Point point, float frame)
        {
            int i = Mathf.FloorToInt(frame);
            Vector4 a = Row(point, i - 1), b = Row(point, i), c = Row(point, i + 1), d = Row(point, i + 2);
            float f = frame - i, size = Size;
            var at = Smoothly(a, b, c, d, 1, 1, 1, f);
            // The way of the preview itself, which moves the layers, does not carry an outside place along.
            Vector4 spot = Flip(transform.position + transform.rotation * Flip(at) * size);
            spot.w = Mathf.Lerp(b.w, c.w, f) * size;
            return spot;
        }

        Vector4 Row(StudioEffectData.Point point, int i)
        {
            // A loop at the end goes on after the preview; anything else stays where it was.
            var phase = data.header.phases[data.header.phases.Length - 1];
            int last = point.frames - 1, turns = phase.loop && i > last ? (i - last + phase.frames - 1) / phase.frames : 0;
            int at = Mathf.Clamp(i - turns * phase.frames, 0, last) * 4;
            float turn = turns > 0 ? point.way[last * 4 + 3] - point.way[(last - phase.frames) * 4 + 3] : 0;
            return new Vector4(point.way[at], point.way[at + 1], point.way[at + 2], point.way[at + 3] + turns * turn);
        }

        // Between b and c on a smooth line through four places, with the seconds from one to the next. See smoothly in src/vfx/effect.ts.
        static Vector3 Smoothly(Vector3 a, Vector3 b, Vector3 c, Vector3 d, float ab, float bc, float cd, float f)
        {
            float p0 = ab > 0 ? Vector3.Distance(a, b) / ab : 0, p1 = bc > 0 ? Vector3.Distance(b, c) / bc : 0, p2 = cd > 0 ? Vector3.Distance(c, d) / cd : 0;
            Vector3 m = Bend(a, c, ab + bc, Mathf.Min(p0, p1)) * bc, n = Bend(b, d, bc + cd, Mathf.Min(p1, p2)) * bc;
            float f2 = f * f, f3 = f2 * f;
            return b * (2 * f3 - 3 * f2 + 1) + m * (f3 - 2 * f2 + f) + c * (3 * f2 - 2 * f3) + n * (f3 - f2);
        }

        // Speed at a place between two others, no faster than three times the slower side.
        static Vector3 Bend(Vector3 from, Vector3 to, float seconds, float slower)
        {
            return seconds > 0 ? Vector3.ClampMagnitude((to - from) / seconds, 3 * slower) : Vector3.zero;
        }

        // Remembers where the effect and the outside places were, so that what is left behind stays there. `frame` is the frame
        // of the preview, or -1 while playing.
        void Remember(float seconds, float frame = -1)
        {
            if (!stage) return;
            var now = Now();
            for (int i = 0; i < past.Count; i++)
            {
                var m = past[i];
                m.age += seconds;
                past[i] = m;
            }
            float span = Step * (History - 1);
            bool still = past.Count > 0 && Same(past[0], now);
            if (still && past.Count > 1 && Same(past[1], now)) past[0] = now; // standing still needs only its first and last moment
            else past.Insert(0, now);
            while (past.Count > 2 && past[past.Count - 2].age > span) past.RemoveAt(past.Count - 1);
            bool rests = still && outside.Count == 0 && (past.Count == 1 || past[1].age >= span);
            if (rests && settled) return;
            settled = rests;
            for (int i = 0, k = 0; i < History; i++)
            {
                float age = i * Step;
                while (k + 1 < past.Count && past[k + 1].age < age) k++;
                Moment a = past[k], b = past[Mathf.Min(k + 1, past.Count - 1)];
                float f = b.age <= a.age ? 0 : Mathf.Clamp01((age - a.age) / (b.age - a.age));
                var at = Vector3.Lerp(a.at, b.at, f);
                var turn = Quaternion.Slerp(a.turn, b.turn, f);
                places[i] = new Vector4(at.x, at.y, at.z, Mathf.Lerp(a.size, b.size, f));
                places[History + i] = new Vector4(turn.x, turn.y, turn.z, turn.w);
            }
            for (int w = 0; w < outside.Count; w++)
            {
                var one = outside[w];
                bool previews = frame >= 0 && !Bound(one);
                if (!previews) Track(one, seconds);
                for (int i = 0, k = 0; i < History; i++)
                    places[History * (2 + w) + i] = previews ? Previewed(one.point, frame - i * one.step * data.header.fps) : Back(one.past, ref k, i * one.step);
            }
            history.SetPixelData(places, 0);
            history.Apply(false);
        }

        // The two rows around a moment of a layer. False when it has not begun or is over.
        bool At(StudioEffectData.Draw draw, Running state, out Between at)
        {
            var phase = data.header.phases[state.index];
            float clock = phase.loop ? Mathf.Repeat(state.clock, phase.frames) : state.clock, row = clock - draw.first;
            at = new Between { seconds = clock / data.header.fps };
            if (phase.loop)
            {
                at.a = (int)row % draw.frames;
                at.b = (at.a + 1) % draw.frames;
            }
            else
            {
                if (row < 0 || row > draw.frames - 1) return false;
                at.a = (int)row;
                at.b = Mathf.Min(at.a + 1, draw.frames - 1);
            }
            at.f = row - Mathf.Floor(row);
            return true;
        }

        static float Value(StudioEffectData.Draw draw, Between at, int i, int k)
        {
            return Mathf.Lerp(draw.track[(at.a * draw.count + i) * 8 + k], draw.track[(at.b * draw.count + i) * 8 + k], at.f);
        }

        void Show()
        {
            if (!stage) return;
            float power = Strength, size = Size;
            var model = Matrix4x4.TRS(Flip(Position), Flip(transform.rotation), Vector3.one * size);
            Bounds trail = new Bounds(Position, Vector3.zero);
            float largest = size;
            foreach (var m in past)
            {
                trail.Encapsulate(Flip(m.at));
                largest = Mathf.Max(largest, m.size);
            }
            bool keyed = false;
            Vector4 direction = default, colour = default, ambient = default;
            var shade = QualitySettings.activeColorSpace == ColorSpace.Linear ? tint.linear : tint;
            foreach (var part in parts)
            {
                var draw = part.draw;
                Running state = null;
                foreach (var s in running)
                    if (s.index == part.phase) state = s;
                Between at = default;
                bool on = state != null && power > 0 && At(draw, state, out at);
                if (part.lamps != null)
                {
                    ShowLamps(part, state, on, at, power, shade);
                    continue;
                }
                part.renderer.enabled = on;
                if (!on) continue;
                var bounds = draw.attached ? new Bounds(Position, Vector3.zero) : trail;
                float times = draw.attached ? size : largest;
                if (draw.type == "strips" && draw.held[0] >= 0)
                {
                    // Wherever the outside places are, and as far around them as the line is stretched.
                    bounds = new Bounds(Flip(places[History * (2 + draw.held[0])]), Vector3.zero);
                    foreach (int w in draw.held)
                        for (int i = 0; w >= 0 && i < (draw.rows < 0 ? History : 1); i++) bounds.Encapsulate(Flip(places[History * (2 + w) + i]));
                    times = largest + (draw.chord > 0 ? bounds.size.magnitude / draw.chord : 0);
                }
                bounds.Expand(2 * draw.reach * times + .01f);
                part.renderer.bounds = bounds;
                var block = part.block;
                block.SetMatrix(Ids.model, model);
                block.SetFloat(Ids.frameA, at.a);
                block.SetFloat(Ids.frameB, at.b);
                block.SetFloat(Ids.fraction, at.f);
                block.SetFloat(Ids.seconds, at.seconds);
                block.SetFloat(Ids.entered, state.clock);
                block.SetFloat(Ids.leftSince, state.left);
                block.SetFloat(Ids.intensity, power);
                block.SetVector(Ids.tint, shade);
                // Swarms thin out, single things stay.
                float share = quality == Quality.High ? 1 : quality == Quality.Medium ? .7f : .4f;
                block.SetFloat(Ids.shown, !draw.body && draw.count > 16 ? (int)(draw.count * share) : draw.count);
                if (draw.type == "volume")
                {
                    if (!keyed) Key(out direction, out colour, out ambient);
                    keyed = true;
                    block.SetVector(Ids.keyDirection, direction);
                    block.SetVector(Ids.keyColor, colour);
                    block.SetVector(Ids.ambient, ambient);
                    block.SetFloat(Ids.stepShare, share);
                    if (part.gas != null)
                    {
                        float now = draw.track[at.a], moment = now + Mathf.Max(0, draw.track[at.b] - now) * at.f;
                        int i = Mathf.Clamp((int)moment, 0, part.gas.Length - 1);
                        block.SetTexture(Ids.gasA, part.gas[i]);
                        block.SetTexture(Ids.gasB, part.gas[Mathf.Min(i + 1, part.gas.Length - 1)]);
                        block.SetFloat(Ids.gasMix, moment - i);
                    }
                }
                part.renderer.SetPropertyBlock(block);
            }
        }

        void ShowLamps(Part part, Running state, bool on, Between at, float power, Color shade)
        {
            var phase = data.header.phases[part.phase];
            if (on && phase.fade > 0)
            {
                power *= Mathf.Clamp01(state.clock / phase.fade);
                if (state.left >= 0) power *= Mathf.Clamp01(1 - state.left / phase.fade);
            }
            for (int i = 0; i < part.lamps.Length; i++)
            {
                var lamp = part.lamps[i];
                lamp.enabled = false;
                if (!on) continue;
                var draw = part.draw;
                float range = Value(draw, at, i, 3) * Size;
                // Candela to Unity's unit, where 1 lights a white wall at 1 m to white.
                var light = new Color(Value(draw, at, i, 4) * shade.r, Value(draw, at, i, 5) * shade.g, Value(draw, at, i, 6) * shade.b) * (power / Mathf.PI);
                if (light.maxColorComponent <= 1e-5f || range <= 0) continue;
                // Built-in lamps fall off with 1 / (1 + 25 d²/r²) instead of 1 / d². Both agree at a fifth of the range; nearer
                // than that the built-in pipeline stays darker, farther away a little brighter.
                if (!GraphicsSettings.currentRenderPipeline) light *= 50 / (range * range);
                bool linear = GraphicsSettings.lightsUseLinearIntensity && QualitySettings.activeColorSpace == ColorSpace.Linear;
                float top = light.maxColorComponent;
                if (!linear)
                {
                    light = light.gamma;
                    top = light.maxColorComponent;
                }
                light /= top;
                light = linear ? light.gamma : light;
                light.a = 1;
                lamp.enabled = true;
                lamp.transform.position = Position + transform.rotation * Flip(new Vector3(Value(draw, at, i, 0), Value(draw, at, i, 1), Value(draw, at, i, 2))) * Size;
                lamp.range = range;
                lamp.color = light;
                lamp.intensity = top;
                var shadows = draw.shadows && quality == Quality.High ? LightShadows.Soft : LightShadows.None;
                if (lamp.shadows == shadows) continue;
                lamp.shadows = shadows;
                if (shadows != LightShadows.None) EffectCameras.CastShadows();
            }
        }

        static Light foundSun;
        static float searched = float.NegativeInfinity;

        // Light that smoke catches from the scene: direction, colour, ambient.
        void Key(out Vector4 direction, out Vector4 colour, out Vector4 ambient)
        {
            var sun = keyLight ? keyLight : RenderSettings.sun;
            if (!sun)
            {
                if (!foundSun && Mathf.Abs(Time.realtimeSinceStartup - searched) > 1)
                {
                    searched = Time.realtimeSinceStartup;
                    foreach (var light in FindObjectsByType<Light>(FindObjectsSortMode.InstanceID))
                        if (light.type == LightType.Directional && light.isActiveAndEnabled && (!foundSun || light.intensity > foundSun.intensity)) foundSun = light;
                }
                sun = foundSun;
            }
            if (!sun || !sun.isActiveAndEnabled)
            {
                direction = new Vector4(-.5f, 1, .6f);
                colour = Vector4.zero;
                ambient = new Vector4(.05f, .05f, .06f);
            }
            else
            {
                Color c = GraphicsSettings.lightsUseLinearIntensity ? sun.color.linear * sun.intensity : (sun.color * sun.intensity).linear;
                direction = Flip(-sun.transform.forward);
                colour = c;
                ambient = (Vector4)c * .15f + new Vector4(.02f, .02f, .025f);
            }
            if (RenderSettings.ambientMode != AmbientMode.Custom) return;
            // Somebody has said what light comes from around; this is its mean.
            var around = RenderSettings.ambientProbe;
            ambient = new Vector4(around[0, 0], around[1, 0], around[2, 0]);
        }

        // -------------------------------------------------------------------------------------- building
        // Whether a layer draws the scene behind it into itself.
        static bool ShowsScene(StudioEffectData.Draw draw)
        {
            return draw.type == "volume" ? draw.skin > 0 : draw.type != "light" && (draw.look.blend == "refract" || draw.look.clear > 0);
        }

        static bool NeedsDepth(StudioEffectData.Draw draw)
        {
            return draw.type == "volume" || (draw.type == "instances" && draw.facing == "camera" && draw.look.blend != "lit");
        }

        bool Build()
        {
            if (stage) return true;
            Problem = data ? EffectCameras.Problem(data) : "no effect data";
            if (Problem != "")
            {
                Debug.LogError("StudioEffect: " + Problem, this);
                return false;
            }
            foreach (var point in data.header.points) outside.Add(new Outside { point = point, step = point.memory / (History - 2) });
            // Two rows for where the effect was, place and turn, and one for each outside place.
            places = new Vector4[History * (2 + outside.Count)];
            history = new Texture2D(History, 2 + outside.Count, TextureFormat.RGBAFloat, false, true) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp, hideFlags = HideFlags.HideAndDontSave };
            stage = new GameObject("Layers") { hideFlags = HideFlags.HideAndDontSave, layer = gameObject.layer };
            stage.transform.SetParent(transform, false);
            for (int p = 0; p < data.header.phases.Length; p++)
            {
                var draws = data.header.phases[p].draws;
                for (int d = 0; d < draws.Length; d++)
                    if (draws[d].type != "shake") parts.Add(draws[d].type == "light" ? Lamps(p, draws[d]) : Layer(p, d, draws[d]));
            }
            EffectCameras.Need(parts.Exists(p => NeedsDepth(p.draw)), parts.Exists(p => ShowsScene(p.draw)), 1);
            Remember(0, 0);
            Show();
            return true;
        }

        GameObject Child(string name)
        {
            var child = new GameObject(name) { hideFlags = HideFlags.HideAndDontSave, layer = gameObject.layer };
            child.transform.SetParent(stage.transform, false);
            return child;
        }

        Part Lamps(int phase, StudioEffectData.Draw draw)
        {
            var lamps = new Light[draw.count];
            for (int i = 0; i < lamps.Length; i++)
            {
                lamps[i] = Child(draw.layer).AddComponent<Light>();
                lamps[i].type = LightType.Point;
                lamps[i].shadowNearPlane = .05f; // of the app: a thin body around a lamp keeps its light in
                lamps[i].enabled = false;
            }
            return new Part { phase = phase, draw = draw, lamps = lamps };
        }

        Part Layer(int phase, int index, StudioEffectData.Draw draw)
        {
            var child = Child(draw.layer);
            child.AddComponent<MeshFilter>().sharedMesh = draw.mesh;
            var renderer = child.AddComponent<MeshRenderer>();
            bool lit = draw.type != "volume" && draw.look.blend == "lit";
            // In the built-in pipeline a volume comes too late to take the picture of the scene itself: other layers are in it by then.
            if (draw.type == "volume" && draw.skin > 0 && !GraphicsSettings.currentRenderPipeline) renderer.sharedMaterials = new[] { data.MaterialOf(phase, index), data.Taking() };
            else renderer.sharedMaterial = data.MaterialOf(phase, index);
            renderer.shadowCastingMode = lit ? ShadowCastingMode.On : ShadowCastingMode.Off;
            renderer.receiveShadows = lit;
            renderer.lightProbeUsage = lit ? LightProbeUsage.BlendProbes : LightProbeUsage.Off;
            renderer.reflectionProbeUsage = lit ? ReflectionProbeUsage.BlendProbes : ReflectionProbeUsage.Off;
            renderer.motionVectorGenerationMode = MotionVectorGenerationMode.Camera;
            renderer.enabled = false;
            var block = new MaterialPropertyBlock();
            block.SetTexture(Ids.history, history);
            return new Part { phase = phase, draw = draw, renderer = renderer, block = block, gas = string.IsNullOrEmpty(draw.gas) ? null : data.FramesOf(draw.gas) };
        }

        static class Ids
        {
            public static readonly int history = Shader.PropertyToID("av_history"), model = Shader.PropertyToID("av_model"),
                frameA = Shader.PropertyToID("av_frame_a"), frameB = Shader.PropertyToID("av_frame_b"), fraction = Shader.PropertyToID("av_fraction"),
                seconds = Shader.PropertyToID("av_seconds"), entered = Shader.PropertyToID("av_entered"), leftSince = Shader.PropertyToID("av_left_since"),
                intensity = Shader.PropertyToID("av_intensity"), tint = Shader.PropertyToID("av_tint"), shown = Shader.PropertyToID("av_shown"),
                keyDirection = Shader.PropertyToID("av_key_direction"), keyColor = Shader.PropertyToID("av_key_color"),
                ambient = Shader.PropertyToID("av_ambient"), stepShare = Shader.PropertyToID("av_step_share"),
                gasA = Shader.PropertyToID("av_gas_a"), gasB = Shader.PropertyToID("av_gas_b"), gasMix = Shader.PropertyToID("av_gas_mix");
        }
    }
}
