using System;
using UnityEngine;
using Random = UnityEngine.Random;

namespace AssetStudio.Sfx
{
    /// <summary>One sound of the game: its takes, how much each play differs, and which take comes next. Play it with a StudioSoundPlayer.</summary>
    public sealed class StudioSound : ScriptableObject
    {
        [Tooltip("They take turns by chance; none is heard twice in a row.")]
        public AudioClip[] takes = new AudioClip[0];
        [Tooltip("Every play is up to this many semitones higher or lower.")]
        [Range(0, 12)] public float pitch;
        [Tooltip("Every play is up to this many dB louder or quieter.")]
        [Range(0, 12)] public float level;
        [Tooltip("Goes on until it is stopped.")]
        public bool loop;

        [NonSerialized] AudioClip[] order = new AudioClip[0];
        [NonSerialized] int next;

        /// <summary>The take whose turn it is. Every take comes once before any comes again.</summary>
        public AudioClip NextTake()
        {
            if (next >= order.Length) Shuffle();
            return order[next++];
        }

        /// <summary>A factor for the pitch of an AudioSource.</summary>
        public float NextPitch() { return Mathf.Pow(2, Random.Range(-pitch, pitch) / 12); }

        /// <summary>A factor for the volume.</summary>
        public float NextLevel() { return Mathf.Pow(10, Random.Range(-level, level) / 20); }

        void Shuffle()
        {
            if (takes.Length == 0) throw new InvalidOperationException("The sound " + name + " has no takes.");
            var last = next > 0 && next <= order.Length ? order[next - 1] : null;
            order = (AudioClip[])takes.Clone();
            for (int i = order.Length - 1; i > 0; i--) Swap(i, Random.Range(0, i + 1));
            if (order.Length > 1 && order[0] == last) Swap(0, Random.Range(1, order.Length));
            next = 0;
        }

        void Swap(int a, int b) { (order[a], order[b]) = (order[b], order[a]); }

        void OnValidate() { order = new AudioClip[0]; next = 0; }
    }
}
