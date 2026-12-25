using UnityEngine;
using UnityEngine.Rendering;

namespace AssetStudio
{
    /// <summary>
    /// Makes the picture of the camera beside it out of light in the built-in render pipeline: darker corners and the filmic curve.
    /// A project with URP has a Volume for this.
    /// </summary>
    [AddComponentMenu("AssetStudio/Studio Picture")]
    [RequireComponent(typeof(Camera))]
    [DisallowMultipleComponent]
    [ExecuteAlways]
    public sealed class StudioPicture : MonoBehaviour
    {
        public Shader shader;
        [Range(0, 1)] public float vignette;

        static readonly int Vignette = Shader.PropertyToID("_Vignette");
        Material made;

        void OnRenderImage(RenderTexture light, RenderTexture picture)
        {
            if (!shader || GraphicsSettings.currentRenderPipeline)
            {
                Graphics.Blit(light, picture);
                return;
            }
            if (!made) made = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            made.SetFloat(Vignette, vignette);
            Graphics.Blit(light, picture, made);
        }

        void OnDisable()
        {
            if (Application.isPlaying) Destroy(made);
            else DestroyImmediate(made);
        }
    }
}
