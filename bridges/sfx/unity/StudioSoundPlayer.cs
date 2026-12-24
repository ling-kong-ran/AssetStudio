using System.Collections.Generic;
using UnityEngine;

namespace AssetStudio.Sfx
{
    /// <summary>Plays a StudioSound with the settings of the AudioSource beside it. A sound that is played again before it has ended goes on under the new one.</summary>
    [RequireComponent(typeof(AudioSource))]
    [AddComponentMenu("AssetStudio/Studio Sound Player")]
    public sealed class StudioSoundPlayer : MonoBehaviour
    {
        public StudioSound sound;
        [Tooltip("Plays when the object appears.")]
        public bool playOnEnable;

        readonly List<AudioSource> voices = new List<AudioSource>();
        AudioSource settings;

        public bool IsPlaying { get { return voices.Exists(voice => voice.isPlaying); } }

        void Awake() { settings = GetComponent<AudioSource>(); }

        void OnEnable() { if (playOnEnable) Play(); }

        void OnDisable() { Stop(); }

        /// <summary>Plays the next take. A loop that is already playing just goes on.</summary>
        public void Play()
        {
            if (sound == null) throw new MissingReferenceException("The StudioSoundPlayer on " + name + " has no sound.");
            if (sound.loop && IsPlaying) return;
            var voice = FreeVoice();
            voice.pitch = settings.pitch * sound.NextPitch();
            voice.loop = sound.loop;
            if (sound.loop)
            {
                voice.clip = sound.NextTake();
                voice.volume = settings.volume * sound.NextLevel();
                voice.Play();
            }
            else
            {
                voice.clip = null;
                voice.PlayOneShot(sound.NextTake(), sound.NextLevel()); // unlike the volume of a source, this may be above 1
            }
        }

        public void Stop() { foreach (var voice in voices) voice.Stop(); }

        AudioSource FreeVoice()
        {
            var voice = voices.Find(one => !one.isPlaying);
            if (voice == null)
            {
                voice = gameObject.AddComponent<AudioSource>();
                voice.playOnAwake = false;
                voices.Add(voice);
            }
            voice.outputAudioMixerGroup = settings.outputAudioMixerGroup;
            voice.mute = settings.mute;
            voice.bypassEffects = settings.bypassEffects;
            voice.bypassListenerEffects = settings.bypassListenerEffects;
            voice.bypassReverbZones = settings.bypassReverbZones;
            voice.priority = settings.priority;
            voice.volume = settings.volume;
            voice.panStereo = settings.panStereo;
            voice.spatialize = settings.spatialize;
            voice.spatializePostEffects = settings.spatializePostEffects;
            voice.dopplerLevel = settings.dopplerLevel;
            voice.minDistance = settings.minDistance;
            voice.maxDistance = settings.maxDistance;
            voice.rolloffMode = settings.rolloffMode;
            voice.velocityUpdateMode = settings.velocityUpdateMode;
            voice.ignoreListenerPause = settings.ignoreListenerPause;
            voice.ignoreListenerVolume = settings.ignoreListenerVolume;
            foreach (var curve in Curves)
                if (curve != AudioSourceCurveType.CustomRolloff || settings.rolloffMode == AudioRolloffMode.Custom)
                    voice.SetCustomCurve(curve, settings.GetCustomCurve(curve));
            return voice;
        }

        // Spatial blend, spread and reverb are curves over the distance; a plain value is one with a single key.
        static readonly AudioSourceCurveType[] Curves = { AudioSourceCurveType.CustomRolloff, AudioSourceCurveType.SpatialBlend, AudioSourceCurveType.Spread, AudioSourceCurveType.ReverbZoneMix };
    }
}
