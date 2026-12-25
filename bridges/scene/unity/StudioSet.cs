using UnityEngine;
using UnityEngine.Rendering;

namespace AssetStudio
{
    /// <summary>
    /// The sky of a set, the light that arrives from all around in it, and its haze. Unity keeps these with a level and not with
    /// a prefab: while the game runs they are those of the set as long as it is there, and those of the level again afterwards.
    /// </summary>
    [AddComponentMenu("AssetStudio/Studio Set")]
    [DisallowMultipleComponent]
    [ExecuteAlways]
    public sealed class StudioSet : MonoBehaviour
    {
        public Material sky;
        [Tooltip("What shiny surfaces mirror.")]
        public Texture around;
        [Tooltip("The same as light on matt surfaces: nine numbers for red, for green and for blue, as in SphericalHarmonicsL2.")]
        public float[] ambient = new float[27];
        public bool haze;
        [ColorUsage(false, true)] public Color hazeColor;
        [Min(0), Tooltip("Share of the light that is lost in a metre.")]
        public float hazeDensity;

        struct Surroundings
        {
            Material sky;
            AmbientMode mode;
            SphericalHarmonicsL2 light;
            DefaultReflectionMode mirrors;
            Texture mirrored;
            float strength, density;
            bool haze;
            Color color;
            FogMode fades;

            public static Surroundings OfTheLevel()
            {
                return new Surroundings
                {
                    sky = RenderSettings.skybox, mode = RenderSettings.ambientMode, light = RenderSettings.ambientProbe, mirrors = RenderSettings.defaultReflectionMode,
                    mirrored = RenderSettings.customReflectionTexture, strength = RenderSettings.reflectionIntensity, haze = RenderSettings.fog, color = RenderSettings.fogColor,
                    fades = RenderSettings.fogMode, density = RenderSettings.fogDensity,
                };
            }

            public static Surroundings Of(StudioSet set)
            {
                return new Surroundings
                {
                    sky = set.sky, mode = AmbientMode.Custom, light = set.Ambient(), mirrors = DefaultReflectionMode.Custom, mirrored = set.around, strength = 1, haze = set.haze,
                    color = set.hazeColor, fades = FogMode.Exponential, density = set.hazeDensity,
                };
            }

            public void Use()
            {
                RenderSettings.skybox = sky;
                RenderSettings.ambientMode = mode;
                RenderSettings.ambientProbe = light;
                RenderSettings.defaultReflectionMode = mirrors;
                RenderSettings.customReflectionTexture = mirrored;
                RenderSettings.reflectionIntensity = strength;
                RenderSettings.fog = haze;
                RenderSettings.fogColor = color;
                RenderSettings.fogMode = fades;
                RenderSettings.fogDensity = density;
            }
        }

        Surroundings before;
        bool used;

        void OnEnable()
        {
            if (Application.isPlaying)
            {
                before = Surroundings.OfTheLevel();
                Surroundings.Of(this).Use();
                used = true;
            }
            // A level that has been given this sky does not keep the light on matt surfaces.
            else if (sky && RenderSettings.skybox == sky) RenderSettings.ambientProbe = Ambient();
        }

        void OnDisable()
        {
            if (used) before.Use();
            used = false;
        }

        SphericalHarmonicsL2 Ambient()
        {
            var made = new SphericalHarmonicsL2();
            for (int i = 0; i < ambient.Length && i < 27; i++) made[i / 9, i % 9] = ambient[i];
            return made;
        }

#if UNITY_EDITOR
        [ContextMenu("Give Its Sky To This Level")]
        void GiveToTheLevel()
        {
            Surroundings.Of(this).Use();
            UnityEditor.SceneManagement.EditorSceneManager.MarkSceneDirty(UnityEngine.SceneManagement.SceneManager.GetActiveScene());
        }
#endif
    }
}
