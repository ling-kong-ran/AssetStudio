using UnityEditor;
using UnityEngine;

namespace AssetStudio
{
    /// <summary>Lets an effect be seen in the scene without starting the game.</summary>
    [CustomEditor(typeof(StudioEffect))]
    public sealed class StudioEffectEditor : Editor
    {
        float frame;
        bool plays, shows;
        double last;

        StudioEffect Effect { get { return (StudioEffect)target; } }

        void OnEnable() { EditorApplication.update += Step; }

        void OnDisable()
        {
            EditorApplication.update -= Step;
            if (shows && Effect) Effect.Release();
        }

        public override void OnInspectorGUI()
        {
            var effect = Effect;
            serializedObject.Update();
            DrawPropertiesExcluding(serializedObject, "m_Script", "points");
            if (effect.Data)
                foreach (var point in effect.Data.header.points) Source(point.name);
            serializedObject.ApplyModifiedProperties();
            if (effect.Problem != "") EditorGUILayout.HelpBox(effect.Problem, MessageType.Error);
            if (!effect.Data) return;
            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Phases", string.Join("  →  ", System.Array.ConvertAll(effect.Data.header.phases, p => p.loop ? p.id + " (loops)" : p.id)));
            if (Application.isPlaying || EditorUtility.IsPersistent(effect)) return;
            EditorGUILayout.BeginHorizontal();
            bool press = GUILayout.Toggle(plays, "Preview", "Button", GUILayout.Width(80));
            if (press != plays)
            {
                plays = press;
                last = EditorApplication.timeSinceStartup;
                Show();
            }
            EditorGUI.BeginChangeCheck();
            frame = EditorGUILayout.Slider(frame, 0, Mathf.Max(1, effect.PreviewFrames));
            if (EditorGUI.EndChangeCheck())
            {
                plays = false;
                Show();
            }
            EditorGUILayout.EndHorizontal();
        }

        // What moves an outside place of the effect in this scene.
        void Source(string point)
        {
            var list = serializedObject.FindProperty("points");
            SerializedProperty entry = null;
            for (int i = 0; i < list.arraySize; i++)
                if (list.GetArrayElementAtIndex(i).FindPropertyRelative("name").stringValue == point) entry = list.GetArrayElementAtIndex(i);
            var now = entry == null ? null : entry.FindPropertyRelative("source").objectReferenceValue;
            var next = EditorGUILayout.ObjectField(new GUIContent(point, "What moves this outside place. A script can also use BindPoint or SetPoint."), now, typeof(Transform), true);
            if (next == now) return;
            if (entry == null)
            {
                list.InsertArrayElementAtIndex(list.arraySize);
                entry = list.GetArrayElementAtIndex(list.arraySize - 1);
                entry.FindPropertyRelative("name").stringValue = point;
            }
            entry.FindPropertyRelative("source").objectReferenceValue = next;
        }

        void Step()
        {
            if (!plays || Application.isPlaying || !Effect || !Effect.Data) return;
            double now = EditorApplication.timeSinceStartup;
            frame += (float)(now - last) * Effect.Data.header.fps * Effect.speed;
            last = now;
            if (frame > Effect.PreviewFrames) frame = 0;
            Show();
            Repaint();
        }

        void Show()
        {
            shows = true;
            Effect.Seek(frame);
            SceneView.RepaintAll();
        }
    }
}
