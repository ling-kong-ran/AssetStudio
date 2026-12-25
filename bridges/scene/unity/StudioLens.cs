using UnityEngine;
#if ASSETSTUDIO_URP
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
#endif

namespace AssetStudio
{
    /// <summary>
    /// Blurs what the camera beside it is not focused on, as wide as its lens would: with the focal length, the aperture, the
    /// focus distance and the sensor of the camera. The depth of field of URP knows neither the camera nor the size of a picture.
    /// </summary>
    [AddComponentMenu("AssetStudio/Studio Lens")]
    [RequireComponent(typeof(Camera))]
    [DisallowMultipleComponent]
    [ExecuteAlways]
    public sealed class StudioLens : MonoBehaviour
    {
#if ASSETSTUDIO_URP
        // How far URP blurs at most, as share of the height of the picture: 14 pixels, or a twentieth.
        const float Pixels = 14, Share = .05f;

        Camera eye;
        Volume blur;
        DepthOfField depth;

        void OnEnable()
        {
            eye = GetComponent<Camera>();
            var holder = new GameObject("Blur") { hideFlags = HideFlags.HideAndDontSave, layer = gameObject.layer };
            holder.transform.SetParent(transform, false);
            blur = holder.AddComponent<Volume>();
            blur.isGlobal = true;
            blur.priority = 1000;
            blur.weight = 0;
            blur.sharedProfile = ScriptableObject.CreateInstance<VolumeProfile>();
            blur.sharedProfile.hideFlags = HideFlags.HideAndDontSave;
            depth = blur.sharedProfile.Add<DepthOfField>();
            depth.mode.Override(DepthOfFieldMode.Bokeh);
            RenderPipelineManager.beginCameraRendering += Before;
        }

        void OnDisable()
        {
            RenderPipelineManager.beginCameraRendering -= Before;
            Discard(blur.sharedProfile);
            Discard(blur.gameObject);
        }

        static void Discard(Object thing)
        {
            if (Application.isPlaying) Destroy(thing);
            else DestroyImmediate(thing);
        }

        void Before(ScriptableRenderContext context, Camera camera)
        {
            blur.weight = camera == eye ? 1 : 0;
            if (camera != eye) return;
            float most = Mathf.Min(Share, Pixels / camera.pixelHeight), aperture = eye.aperture * 2 * eye.sensorSize.y * most, length = eye.focalLength;
            if (aperture < 1) // the widest that URP knows: a longer lens blurs as much
            {
                length /= Mathf.Sqrt(aperture);
                aperture = 1;
            }
            depth.focusDistance.Override(eye.focusDistance);
            depth.focalLength.Override(length);
            depth.aperture.Override(aperture);
        }
#endif
    }
}
