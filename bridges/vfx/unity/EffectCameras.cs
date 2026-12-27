using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
#if ASSETSTUDIO_URP
using UnityEngine.Rendering.Universal;
#endif

namespace AssetStudio
{
    /// <summary>
    /// Smoke stops at the solid scene, and some layers bend the picture behind them or show it through themselves. Both need
    /// pictures a camera only takes when asked, so while such an effect exists every camera is asked for them.
    /// </summary>
    static class EffectCameras
    {
        static int depth, picture;
        static bool listening;
        static readonly int HasPicture = Shader.PropertyToID("av_has_picture");

        public static string Problem(StudioEffectData data)
        {
            if (data.header.version != 3) return "the player does not know format " + data.header.version + ", export the effect again";
            foreach (var shader in new[] { data.glow, data.lit, data.clear, data.bend, data.volume, data.picture })
                if (!shader || !shader.isSupported) return "a shader of the player is missing or not supported by this graphics card";
            var pipeline = GraphicsSettings.currentRenderPipeline;
#if ASSETSTUDIO_URP
            if (pipeline is UniversalRenderPipelineAsset) return "";
#endif
            return pipeline ? "effects need the built-in render pipeline or URP 12 and later, this project uses " + pipeline.GetType().Name : "";
        }

        public static void Need(bool depthOfScene, bool pictureOfScene, int change)
        {
            depth += depthOfScene ? change : 0;
            picture += pictureOfScene ? change : 0;
            bool any = depth + picture > 0;
            if (any == listening) return;
            listening = any;
            Camera.onPreCull -= BuiltIn;
            if (any) Camera.onPreCull += BuiltIn;
#if ASSETSTUDIO_URP
            RenderPipelineManager.beginCameraRendering -= Universal;
            if (any) RenderPipelineManager.beginCameraRendering += Universal;
#endif
        }

        static void BuiltIn(Camera camera)
        {
            if (depth > 0) camera.depthTextureMode |= DepthTextureMode.Depth;
            Shader.SetGlobalFloat(HasPicture, 1);
        }

#if ASSETSTUDIO_URP
        static readonly Pictures pictures = new Pictures();
        // What the console has been told already: once for each camera, once for the shadows.
        static readonly HashSet<Camera> told = new HashSet<Camera>();
        static bool toldShadows;

        static void Universal(ScriptableRenderContext context, Camera camera)
        {
            var asset = GraphicsSettings.currentRenderPipeline as UniversalRenderPipelineAsset;
            if (!asset) return;
            var renderer = camera.TryGetComponent(out UniversalAdditionalCameraData extra) ? extra.scriptableRenderer : asset.scriptableRenderer;
            bool takes = renderer is UniversalRenderer;
            Shader.SetGlobalFloat(HasPicture, takes && picture > 0 ? 1 : 0);
            if (!takes)
            {
                if (camera.cameraType != CameraType.Preview && told.Add(camera))
                    Debug.LogError("StudioEffect: camera '" + camera.name + "' draws with " + (renderer == null ? "no renderer" : renderer.GetType().Name)
                        + ", which takes no picture of the scene. Layers that bend the background or let it through are missing on it, and smoke is not cut off by objects."
                        + " Choose a renderer of the type Universal Renderer for this camera, in the camera or in the URP asset '" + asset.name + "'", camera);
                return;
            }
            pictures.ConfigureInput((depth > 0 ? ScriptableRenderPassInput.Depth : 0) | (picture > 0 ? ScriptableRenderPassInput.Color : 0));
            renderer.EnqueuePass(pictures);
        }

        // Draws nothing. Its place in the frame makes URP take the pictures before anything transparent is drawn, whatever
        // the settings of the pipeline and the camera say.
        sealed class Pictures : ScriptableRenderPass
        {
            public Pictures() { renderPassEvent = RenderPassEvent.BeforeRenderingTransparents; }
#if UNITY_6000_0_OR_NEWER
            public override void RecordRenderGraph(UnityEngine.Rendering.RenderGraphModule.RenderGraph graph, ContextContainer frame) { }
#endif
#if !UNITY_6000_3_OR_NEWER || URP_COMPATIBILITY_MODE
#pragma warning disable 618, 672
            public override void Execute(ScriptableRenderContext context, ref RenderingData data) { }
#pragma warning restore 618, 672
#endif
        }
#endif

        /// <summary>Called when a light of an effect starts to cast shadows, which a URP project can have switched off.</summary>
        public static void CastShadows()
        {
#if ASSETSTUDIO_URP
            if (toldShadows || !(GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset asset) || asset.supportsAdditionalLightShadows) return;
            toldShadows = true;
            Debug.LogWarning("StudioEffect: the light of an effect shines through objects, because the URP asset '" + asset.name
                + "' has Cast Shadows switched off under Lighting, Additional Lights", asset);
#endif
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void Forget()
        {
            // Without a domain reload the counts of the last run would stay.
            Need(true, false, -depth);
            Need(false, true, -picture);
#if ASSETSTUDIO_URP
            told.Clear();
            toldShadows = false;
#endif
        }
    }
}
