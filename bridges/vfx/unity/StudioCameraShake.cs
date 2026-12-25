using UnityEngine;

namespace AssetStudio
{
    /// <summary>
    /// Shakes the camera it is on with every effect that is seen, as strongly as it is felt where the camera stands. Only what the
    /// camera sees moves, never its Transform, so it goes together with whatever moves the camera.
    /// </summary>
    [AddComponentMenu("AssetStudio/Studio Camera Shake")]
    [RequireComponent(typeof(Camera))]
    [DisallowMultipleComponent]
    [DefaultExecutionOrder(1000)] // after the effects
    public sealed class StudioCameraShake : MonoBehaviour
    {
        Camera eye;
        bool shaken;

        void OnEnable() { eye = GetComponent<Camera>(); }

        void OnDisable() { Rest(); }

        void LateUpdate()
        {
            Rest();
            var by = Vector4.zero;
            foreach (var effect in StudioEffect.Enabled) by += effect.CameraShake(transform.position);
            if (by == Vector4.zero) return;
            shaken = true;
            // To the right, up, and turned against the clock, as in the picture.
            var thrown = Matrix4x4.TRS(new Vector3(by.x, by.y), Quaternion.AngleAxis(by.w, Vector3.forward), Vector3.one);
            eye.worldToCameraMatrix = (eye.cameraToWorldMatrix * thrown).inverse;
        }

        void Rest()
        {
            if (shaken) eye.ResetWorldToCameraMatrix();
            shaken = false;
        }
    }
}
