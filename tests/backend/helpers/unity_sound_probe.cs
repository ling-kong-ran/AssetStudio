// Runs in Unity for test_sound_engines.py. Make puts every sound into a scene; Play opens the scene, plays the sounds and writes
// to out.json what they are and what was heard of them.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AssetStudio.Sfx;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public class Probe : MonoBehaviour
{
    [Serializable] class Take { public string name; public float seconds; public int channels, rate; }
    [Serializable] class Sound { public string name; public bool loop, plays, two, stops; public Take[] takes; public string[] turns; public float[] pitches, levels; }
    [Serializable] class Out { public List<Sound> sounds = new List<Sound>(); public List<string> wrong = new List<string>(); }
    static readonly Out said = new Out();

    public static void Make()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
        new GameObject("Ears", typeof(AudioListener));
        foreach (var guid in AssetDatabase.FindAssets("t:StudioSound"))
        {
            var sound = AssetDatabase.LoadAssetAtPath<StudioSound>(AssetDatabase.GUIDToAssetPath(guid));
            new GameObject(sound.name).AddComponent<StudioSoundPlayer>().sound = sound;
        }
        EditorSceneManager.SaveScene(scene, "Assets/game.unity");
    }

    public static void Play()
    {
        Application.logMessageReceived += (text, stack, kind) => { if (kind != LogType.Log && kind != LogType.Warning) said.wrong.Add(text + "\n" + stack); };
        EditorSettings.enterPlayModeOptionsEnabled = true;
        EditorSettings.enterPlayModeOptions = EnterPlayModeOptions.DisableDomainReload;
        EditorSceneManager.OpenScene("Assets/game.unity");
        EditorApplication.playModeStateChanged += state => { if (state == PlayModeStateChange.EnteredPlayMode) new GameObject("Probe", typeof(Probe)); };
        EditorApplication.isPlaying = true;
    }

    IEnumerator Start()
    {
        foreach (var player in FindObjectsByType<StudioSoundPlayer>(FindObjectsSortMode.None))
        {
            var sound = player.sound;
            var row = new Sound { name = sound.name, loop = sound.loop };
            row.takes = sound.takes.Select(clip => new Take { name = clip.name, seconds = clip.length, channels = clip.channels, rate = clip.frequency }).ToArray();
            row.turns = Enumerable.Range(0, 60).Select(_ => sound.NextTake().name).ToArray();
            row.pitches = Enumerable.Range(0, 60).Select(_ => sound.NextPitch()).ToArray();
            row.levels = Enumerable.Range(0, 60).Select(_ => sound.NextLevel()).ToArray();
            player.Play();
            yield return null;
            row.plays = player.IsPlaying;
            player.Play();
            yield return null;
            row.two = player.GetComponents<AudioSource>().Count(voice => voice.isPlaying) == 2;
            player.Stop();
            yield return null;
            row.stops = !player.IsPlaying;
            said.sounds.Add(row);
        }
        File.WriteAllText("out.json", JsonUtility.ToJson(said));
        EditorApplication.Exit(0);
    }
}
