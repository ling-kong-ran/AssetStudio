using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using UnityEngine;
using UnityEngine.UIElements;

namespace AssetStudio.Ui
{
    /// <summary>
    /// A screen in the game: fits it to the window, gives it the focus, leads keyboard and pad as in the design, shows the
    /// texts in a language, and hands its elements to the game's code.
    ///
    ///     var screen = GetComponent&lt;StudioScreen&gt;();
    ///     screen.Find&lt;Button&gt;("play").clicked += Play;
    ///     screen.Find&lt;Slider&gt;("volume").RegisterValueChangedCallback(change =&gt; SetVolume(change.newValue));
    ///     screen.Find&lt;Label&gt;("slot1/amount").text = "12";
    ///     screen.Show("warning", true);
    ///     screen.Language = "de";
    ///
    /// As with every UIDocument, the elements are new ones each time the object is enabled.
    /// </summary>
    [RequireComponent(typeof(UIDocument)), DefaultExecutionOrder(-90), DisallowMultipleComponent]
    public sealed class StudioScreen : MonoBehaviour
    {
        [Serializable]
        public struct Link
        {
            public string from;
            public NavigationMoveEvent.Direction way;
            public string to;
        }

        [Tooltip("Sizes this screen is made for, all in the same px. The one that is shaped most like the window is taken, and the whole is scaled to it.")]
        [SerializeField] Vector2Int[] sizes = Array.Empty<Vector2Int>();
        [Tooltip("Off: the panel settings of the document decide alone how large everything is.")]
        [SerializeField] bool scaled = true;
        [Tooltip("The control that has the focus when the screen opens.")]
        [SerializeField] string focus = "";
        [Tooltip("Where keyboard and pad go instead of to the next or nearest control.")]
        [SerializeField] Link[] links = Array.Empty<Link>();
        [Tooltip("The texts in every language.")]
        [SerializeField] TextAsset texts;
        [Tooltip("Language it opens in. Empty: the texts as they stand in the document.")]
        [SerializeField] string language = "";

        [Serializable]
        class Table { public Words[] languages = Array.Empty<Words>(); }
        [Serializable]
        class Words { public string language; public Word[] texts = Array.Empty<Word>(); }
        [Serializable]
        class Word { public string key, text; }

        UIDocument _document;
        PanelSettings _fitted;
        Vector2 _window;
        Dictionary<string, Dictionary<string, string>> _words;
        readonly Dictionary<(VisualElement, NavigationMoveEvent.Direction), VisualElement> _links = new();

        UIDocument Document => _document != null ? _document : _document = GetComponent<UIDocument>();

        /// <summary>Everything on the screen.</summary>
        public VisualElement Root => Document.rootVisualElement;

        /// <summary>The languages there are texts for.</summary>
        public IReadOnlyCollection<string> Languages => Tables.Keys;

        /// <summary>One of `Languages`, or "" for the texts as they stand in the document.</summary>
        public string Language
        {
            get => language;
            set
            {
                if (value != "" && !Tables.ContainsKey(value)) throw new ArgumentException($"{name} has no texts for \"{value}\", only for {string.Join(", ", Languages)}");
                language = value;
                Translate(Root);
            }
        }

        /// <summary>
        /// An element by the name it has in the document. What lies inside of a component has the name of that component before
        /// its own, as in "slot1/amount".
        /// </summary>
        public T Find<T>(string path) where T : VisualElement
        {
            var at = Reach(path);
            // An instance of a component is a TemplateContainer around it.
            while (at is TemplateContainer && typeof(T) != typeof(TemplateContainer) && at.childCount > 0) at = at[0];
            return at as T ?? throw new ArgumentException($"\"{path}\" in {name} is a {at.GetType().Name}, not a {typeof(T).Name}");
        }

        /// <summary>Shows or hides an element. One that is hidden takes no room.</summary>
        public void Show(string path, bool shown) => Reach(path).style.display = shown ? DisplayStyle.Flex : DisplayStyle.None;

        /// <summary>Shows the language of the screen in elements that were added to it by the game.</summary>
        public void Translate(VisualElement elements)
        {
            if (elements == null) return;
            var table = language == "" ? null : Tables[language];
            var culture = Culture(language);
            elements.Query<VisualElement>().Where(one => one is ITranslated { textKey: { Length: > 0 } }).ForEach(one =>
            {
                var translated = (ITranslated)one;
                translated.Translate(table != null && table.TryGetValue(translated.textKey, out var text) ? text : null, culture);
            });
        }

        VisualElement Reach(string path)
        {
            var at = Root ?? throw new InvalidOperationException($"{name} is not enabled, so its document has no elements yet");
            foreach (var part in path.Split('/')) at = Within(at, part) ?? throw new ArgumentException($"{name} has no \"{part}\" for \"{path}\"");
            return at;
        }

        static VisualElement Within(VisualElement above, string wanted)
        {
            foreach (var child in above.Children())
            {
                if (child.name == wanted) return child;
                if (child is not TemplateContainer && Within(child, wanted) is { } found) return found;
            }
            return null;
        }

        static CultureInfo Culture(string language)
        {
            try { return CultureInfo.GetCultureInfo(language); }
            catch (CultureNotFoundException) { return CultureInfo.InvariantCulture; }
        }

        Dictionary<string, Dictionary<string, string>> Tables => _words ??= texts == null
            ? new Dictionary<string, Dictionary<string, string>>()
            : JsonUtility.FromJson<Table>(texts.text).languages.ToDictionary(one => one.language, one => one.texts.ToDictionary(word => word.key, word => word.text));

        void OnEnable()
        {
            if (Root == null) return;
            _window = Vector2.zero;
            Fit();
            _links.Clear();
            foreach (var link in links) _links[(Find<VisualElement>(link.from), link.way)] = Find<VisualElement>(link.to);
            Root.RegisterCallback<NavigationMoveEvent>(move => { if (!Writes(move)) Lead(move); }, TrickleDown.TrickleDown);
            Root.RegisterCallback<NavigationMoveEvent>(move => { if (Writes(move)) Lead(move); });
            Root.RegisterCallback<FocusInEvent>(Reveal);
            if (language != "") Translate(Root);
            if (focus != "") Root.schedule.Execute(() => Find<VisualElement>(focus).Focus());
        }

        void Update() => Fit();

        void OnDestroy()
        {
            if (_fitted != null) Destroy(_fitted);
        }

        void Fit()
        {
            var panel = Document.panelSettings;
            if (!scaled || sizes.Length == 0 || panel == null) return;
            var target = panel.targetTexture;
            var window = target != null ? new Vector2(target.width, target.height) : new Vector2(Screen.width, Screen.height);
            if (window == _window || window.x <= 0 || window.y <= 0) return;
            _window = window;
            float Apart(Vector2Int size) => Mathf.Abs(Mathf.Log(window.x * size.y / (window.y * size.x)));
            var best = sizes[0];
            foreach (var size in sizes) if (Apart(size) < Apart(best) - 0.001f) best = size;
            if (panel.referenceResolution == best) return;
            // Its own copy: the asset may be in use by other documents.
            if (panel != _fitted) Document.panelSettings = _fitted = Instantiate(panel);
            _fitted.referenceResolution = best;
        }

        /// <summary>Whether this may move the cursor in a text field. The field lets it go on when it came from a pad.</summary>
        static bool Writes(NavigationMoveEvent move) =>
            move.direction is NavigationMoveEvent.Direction.Left or NavigationMoveEvent.Direction.Right && (move.target as VisualElement)?.GetFirstOfType<TextField>() != null;

        void Lead(NavigationMoveEvent move)
        {
            // What has the focus is a part inside of the control.
            if (move.target is not VisualElement from || from.GetFirstOfType<StudioSlider>() is { } slider && slider.Along(move.direction) != 0) return;
            for (var at = from; at != null; at = at.parent)
                if (_links.TryGetValue((at, move.direction), out var to) && to.canGrabFocus)
                {
                    Go(to);
                    return;
                }
            // With nothing ahead Unity decides: it begins again on the other side, or goes to another document.
            if (Nearest(from, move.direction) is { } found) Go(found);

            void Go(VisualElement to)
            {
                to.Focus();
                move.StopPropagation();
                from.focusController.IgnoreEvent(move);
            }
        }

        /// <summary>
        /// The control ahead that is near, and rather straight ahead than aside: the rule by which the workshop shows the ways of the
        /// focus. Unity by itself would only go to what is straight ahead.
        /// </summary>
        VisualElement Nearest(VisualElement from, NavigationMoveEvent.Direction way)
        {
            var (axis, sign) = way switch
            {
                NavigationMoveEvent.Direction.Left => (0, -1),
                NavigationMoveEvent.Direction.Right => (0, 1),
                NavigationMoveEvent.Direction.Up => (1, -1),
                NavigationMoveEvent.Direction.Down => (1, 1),
                _ => (0, 0),
            };
            var controls = Controls(Root).ToList();
            var here = controls.Find(one => one == from || one.Contains(from));
            if (sign == 0 || here == null) return null;
            VisualElement best = null;
            var least = float.PositiveInfinity;
            foreach (var one in controls)
            {
                var off = one.worldBound.center - here.worldBound.center;
                var ahead = off[axis] * sign;
                var far = ahead + 2 * Mathf.Abs(off[1 - axis]);
                if (one != here && ahead > 0.5f && far < least) (best, least) = (one, far);
            }
            return best;
        }

        /// <summary>What can have the focus, without the parts of a control that have it for the whole.</summary>
        static IEnumerable<VisualElement> Controls(VisualElement above)
        {
            foreach (var child in above.Children())
            {
                var one = child.canGrabFocus && child.tabIndex >= 0;
                if (one) yield return child;
                if (one && child.delegatesFocus) continue;
                foreach (var inside in Controls(child)) yield return inside;
            }
        }

        static void Reveal(FocusInEvent focused)
        {
            for (var at = (focused.target as VisualElement)?.parent; at != null; at = at.parent)
                if (at is ScrollView view) view.ScrollTo((VisualElement)focused.target);
        }
    }
}
