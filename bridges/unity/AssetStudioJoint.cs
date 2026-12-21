// Unity 6000.3 runtime component. Keep this file outside any Editor folder.
// AssetStudioPrefab.cs adds it to each moving part listed in joints.json.
using System;
using UnityEngine;

namespace AssetStudioTools
{
    [DisallowMultipleComponent]
    public sealed class AssetStudioJoint : MonoBehaviour
    {
        public enum Kind { Hinge, Spin, Slide }

        [SerializeField] Kind type;
        [Tooltip("Direction in the parent's space")]
        [SerializeField] Vector3 axis = Vector3.right;
        [Tooltip("Point on the rotation axis in the parent's space")]
        [SerializeField] Vector3 origin;
        [SerializeField] float min, max;
        [Tooltip("Degrees for Hinge and Spin, metres for Slide. Same sign and range as joints.json.")]
        [SerializeField] float value;
        [SerializeField, HideInInspector] Vector3 restPosition;
        [SerializeField, HideInInspector] Quaternion restRotation = Quaternion.identity;
        [SerializeField, HideInInspector] bool configured;

        public Kind Type => type;
        public Vector3 Axis => axis;
        public Vector3 Origin => origin;
        public float Min => type == Kind.Spin ? float.NegativeInfinity : min;
        public float Max => type == Kind.Spin ? float.PositiveInfinity : max;

        public float Value
        {
            get => value;
            set { this.value = type == Kind.Spin ? value : Mathf.Clamp(value, min, max); Apply(); }
        }

        // Called once by the prefab builder after the part is under its joint parent.
        public void Setup(string kind, float[] gltfAxis, float[] gltfOrigin, float[] range, Transform root)
        {
            type = kind == "hinge" ? Kind.Hinge : kind == "spin" ? Kind.Spin : kind == "slide" ? Kind.Slide
                : throw new ArgumentException("Unknown joint type " + kind);
            // Origin is optional and unused for slides. Elsewhere it defaults to the part's pivot.
            var parent = transform.parent;
            var pivot = root.InverseTransformPoint(transform.position);
            ToParentSpace(new Vector3(gltfAxis[0], gltfAxis[1], gltfAxis[2]), gltfOrigin != null
                ? new Vector3(gltfOrigin[0], gltfOrigin[1], gltfOrigin[2]) : new Vector3(-pivot.x, pivot.y, pivot.z),
                Quaternion.Inverse(root.rotation) * parent.rotation, root.InverseTransformPoint(parent.position),
                out axis, out origin);
            min = range != null ? range[0] : 0;
            max = range != null ? range[1] : 0;
            restPosition = transform.localPosition;
            restRotation = transform.localRotation;
            value = 0;
            configured = true;
        }

        // glTFast mirrors X, so glTF points and directions flip X here. The parent pose is relative
        // to the asset root, in Unity axes.
        public static void ToParentSpace(Vector3 gltfAxis, Vector3 gltfOrigin, Quaternion parentRotation,
            Vector3 parentPosition, out Vector3 axis, out Vector3 origin)
        {
            var inverse = Quaternion.Inverse(parentRotation);
            axis = (inverse * new Vector3(-gltfAxis.x, gltfAxis.y, gltfAxis.z)).normalized;
            origin = inverse * (new Vector3(-gltfOrigin.x, gltfOrigin.y, gltfOrigin.z) - parentPosition);
        }

        // The mirror also reverses handedness: a right-handed turn by v in glTF is AngleAxis(-v) here.
        public static void Pose(Kind kind, Vector3 axis, Vector3 origin, float value, Vector3 restPosition,
            Quaternion restRotation, out Vector3 position, out Quaternion rotation)
        {
            if (kind == Kind.Slide)
            {
                position = restPosition + axis * value;
                rotation = restRotation;
                return;
            }
            var turn = Quaternion.AngleAxis(-value, axis);
            position = origin + turn * (restPosition - origin);
            rotation = turn * restRotation;
        }

        void Apply()
        {
            if (!configured) return;
            Pose(type, axis, origin, value, restPosition, restRotation, out var position, out var rotation);
            transform.localPosition = position;
            transform.localRotation = rotation;
        }

        // Inspector edits pose the part in edit mode as well.
        void OnValidate() => Value = value;
    }
}
