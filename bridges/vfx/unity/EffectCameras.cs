using UnityEngine;
using UnityEngine.Rendering;
#if ASSETSTUDIO_URP
using UnityEngine.Rendering.Universal;
#endif

namespace AssetStudio
{
    /// <summary>
    /// Smoke stops at the solid scene and heat bends the picture behind it. Both need pictures a camera only takes when
    /// asked, so while such an effect exists every camera is asked for them.
    /// </summary>
    static class EffectCameras
    {
        static int depth, picture;
        static bool listening;
        static readonly int HasPicture = Shader.PropertyToID("av_has_picture");

        public static string Problem(StudioEffectData data)
        {
            if (data.header.version != 3) return "the player does not know format " + data.header.version + ", export the effect again";
            foreach (var shader in new[] { data.glow, data.lit, data.bend, data.volume })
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

        static void Universal(ScriptableRenderContext context, Camera camera)
        {
            var asset = GraphicsSettings.currentRenderPipeline as UniversalRenderPipelineAsset;
            if (!asset) return;
            var renderer = camera.TryGetComponent(out UniversalAdditionalCameraData extra) ? extra.scriptableRenderer : asset.scriptableRenderer;
            bool takes = renderer is UniversalRenderer;
            Shader.SetGlobalFloat(HasPicture, takes && picture > 0 ? 1 : 0);
            if (!takes) return;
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

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void Forget()
        {
            // Without a domain reload the counts of the last run would stay.
            Need(true, false, -depth);
            Need(false, true, -picture);
        }
    }
}
