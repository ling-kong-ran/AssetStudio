using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.TextCore.LowLevel;
using UnityEngine.TextCore.Text;
using UnityEngine.UIElements;

namespace AssetStudio.Ui
{
    /// <summary>A text of the interface that has a translation. StudioScreen gives it the one of its language.</summary>
    public interface ITranslated
    {
        string textKey { get; }
        /// <summary>null: the text it was written with.</summary>
        void Translate(string text, CultureInfo culture);
    }

    /// <summary>
    /// A label with what USS has no word for: the distance of its lines and letters, capital letters, an end after some lines, and
    /// letters that get smaller until they fit. An outline (-unity-text-outline) lies behind its letters, so that the outer half of
    /// its width is seen. Use `text` as in any label.
    /// </summary>
    [UxmlElement]
    public partial class StudioText : Label, ITranslated
    {
        const float Smallest = 0.5f, Step = 0.02f;
        const int Finer = 16;  // Unity measures in whole px, which add up along a row

        [UxmlAttribute] public string textKey { get; set; }

        /// <summary>Shows the text in capital letters.</summary>
        [UxmlAttribute]
        public bool upper { get => _upper; set { _upper = value; Show(); } }

        /// <summary>Text that goes on after so many lines ends with "…" there, or gets smaller with `shrink`. 0 for any number of lines.</summary>
        [UxmlAttribute]
        public int maxLines { get => _maxLines; set { _maxLines = value; Show(); } }

        /// <summary>Makes the letters smaller, down to half, until the text fits.</summary>
        [UxmlAttribute]
        public bool shrink { get => _shrink; set { _shrink = value; Show(); } }

        static readonly Regex Unbroken = new(@"[^\s\p{Lo}-]+-?");  // a line can end behind any letter of Chinese or Japanese

        bool _upper, _shrink;
        int _maxLines;
        string _written, _original;
        CultureInfo _culture = CultureInfo.InvariantCulture;
        readonly Lettering _lettering = new();
        Vector2 _room;
        Face _face;

        public StudioText()
        {
            enableRichText = false;
            RegisterCallback<CustomStyleResolvedEvent>(_ => Style());
            RegisterCallback<GeometryChangedEvent>(_ => { if (_room != contentRect.size) Fit(); });
        }

        public override string text
        {
            get => _written ?? "";
            set { _written = value; Show(); }
        }

        public void Translate(string text, CultureInfo culture)
        {
            _original ??= _written;
            _culture = culture;
            this.text = text ?? _original;
        }

        string Shown => _upper ? (_written ?? "").Replace("ß", "SS").ToUpper(_culture) : _written ?? "";

        bool Wraps => resolvedStyle.whiteSpace is WhiteSpace.Normal or WhiteSpace.PreWrap;

        /// <summary>
        /// As high as its lines are apart, and as wide as its longest line, whatever room there is; one that wraps does so where it
        /// has to end. Without a text it takes no room.
        /// </summary>
        protected override Vector2 DoMeasure(float width, MeasureMode widthMode, float height, MeasureMode heightMode)
        {
            if (base.text == "") return new Vector2(widthMode == MeasureMode.Exactly ? width : 0, heightMode == MeasureMode.Exactly ? height : 0);
            if (widthMode == MeasureMode.Exactly) return InLines(base.DoMeasure(width, widthMode, height, heightMode), height, heightMode);
            var most = Wraps && resolvedStyle.maxWidth.keyword != StyleKeyword.None ? resolvedStyle.maxWidth.value : float.PositiveInfinity;
            var wide = Mathf.Clamp(Wide(base.text, resolvedStyle.fontSize), 0, most);
            var needs = base.DoMeasure(wide, wide < most ? MeasureMode.Undefined : MeasureMode.Exactly, height, heightMode);
            return InLines(new Vector2(wide, needs.y), height, heightMode);
        }

        /// <summary>The longest line, with the space that belongs to its last letter.</summary>
        float Wide(string some, float size) => MeasureTextSize(some, 0, MeasureMode.Undefined, 0, MeasureMode.Undefined, size * Finer).x / Finer
            + (_lettering.Size > 0 ? _lettering.Spacing * size / _lettering.Size : 0);

        Vector2 InLines(Vector2 needs, float height, MeasureMode heightMode)
        {
            if (_lettering.Line > 0 && heightMode != MeasureMode.Exactly)
            {
                var line = _lettering.Line * resolvedStyle.fontSize / _lettering.Size;
                needs.y = Mathf.Max(1, Mathf.Round(needs.y / line)) * line;
                if (heightMode == MeasureMode.AtMost) needs.y = Mathf.Min(needs.y, height);
            }
            return needs;
        }

        void Show()
        {
            Put(Shown);
            Fit();
        }

        void Put(string shown)
        {
            base.text = shown;
            if (_face != null) _face.text = shown;
        }

        void Style()
        {
            _lettering.Apply(this);
            // Unity draws an outline to both sides of the edge of a letter: the letters once more, over it.
            if (resolvedStyle.unityTextOutlineWidth > 0 && _face == null) hierarchy.Add(_face = new Face(this, base.text));
            if (_face != null) _face.EndsAs(resolvedStyle.textOverflow);
            Fit();
        }

        void Fit()
        {
            if (panel == null || _lettering.Size <= 0 || float.IsNaN(contentRect.width)) return;
            _room = contentRect.size;
            if (_maxLines > 0 && !_shrink && _room.x > 0) Put(Cut(Shown));
            if (_shrink && _room.x > 0 && _room.y > 0) style.fontSize = _lettering.Size * Fitting(Shown);
        }

        /// <summary>The letters without their outline. Unity does not measure a text that has something in it, so this gives it its size.</summary>
        sealed class Face : Label
        {
            readonly StudioText _of;

            internal Face(StudioText of, string text) : base(text)
            {
                _of = of;
                pickingMode = PickingMode.Ignore;
                enableRichText = false;
                AddToClassList("studio-text__face");
            }

            internal void EndsAs(TextOverflow overflow)
            {
                style.textOverflow = overflow;
                style.overflow = overflow == TextOverflow.Ellipsis ? Overflow.Hidden : Overflow.Visible;
            }

            protected override Vector2 DoMeasure(float width, MeasureMode widthMode, float height, MeasureMode heightMode) => _of.DoMeasure(width, widthMode, height, heightMode);
        }

        string Cut(string whole)
        {
            var most = (_maxLines + 0.5f) * _lettering.Line;
            bool Fits(string some) => MeasureTextSize(some, _room.x, MeasureMode.Exactly, 0, MeasureMode.Undefined).y <= most;
            if (_lettering.Line <= 0 || Fits(whole)) return whole;
            int low = 0, high = whole.Length;
            while (low < high)
            {
                var middle = (low + high + 1) / 2;
                if (Fits(whole[..middle].TrimEnd() + "…")) low = middle;
                else high = middle - 1;
            }
            if (low > 0 && char.IsHighSurrogate(whole[low - 1])) low--;
            return whole[..low].TrimEnd() + "…";
        }

        float Fitting(string shown)
        {
            var wraps = Wraps;
            // Unity would break a word that is too long for a line.
            var wide = wraps ? Unbroken.Matches(shown).Select(one => Wide(one.Value, _lettering.Size)).DefaultIfEmpty().Max() : Wide(shown, _lettering.Size);
            for (var scale = 1f; scale > Smallest; scale -= Step)
            {
                if (wide * scale > _room.x + 0.5f) continue;
                var high = MeasureTextSize(shown, wraps ? _room.x : 0, wraps ? MeasureMode.Exactly : MeasureMode.Undefined, 0, MeasureMode.Undefined, _lettering.Size * scale).y;
                var line = _lettering.Line * scale;
                if (line > 0) high = Mathf.Round(high / line) * line;
                if (high <= _room.y + 0.5f && (_maxLines <= 0 || high <= (_maxLines + 0.5f) * line)) return scale;
            }
            return Smallest;
        }
    }

    /// <summary>
    /// The distances --studio-line-height and --studio-letter-spacing of an element, in px. They belong to a font for Unity, so the
    /// element gets a copy of its font for them. The letters stand in the middle of their line, as on a web page.
    /// --studio-font-family and --studio-font-style name a font of the player's computer, for one that cannot be part of the game.
    /// </summary>
    sealed class Lettering
    {
        static readonly CustomStyleProperty<float> LineHeight = new("--studio-line-height"), LetterSpacing = new("--studio-letter-spacing");
        static readonly CustomStyleProperty<string> Family = new("--studio-font-family"), Cut = new("--studio-font-style");
        static readonly Dictionary<(UnityEngine.Object, string, string, int, int, int), FontAsset> Made = new();
        const int Sampled = 90, Around = 9, Atlas = 1024;  // px, as Unity takes them by itself
        static readonly HashSet<string> Missing = new();

        FontDefinition _font;

        /// <summary>The size of the letters in the style sheet, and the distances at that size. 0: not known.</summary>
        internal float Size { get; private set; }
        internal float Line { get; private set; }
        internal float Spacing { get; private set; }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void Forget()
        {
            Made.Clear();
            Missing.Clear();
        }

        internal void Apply(VisualElement one)
        {
            // What was set here before is not what the style sheet says.
            if (one.style.fontSize.keyword == StyleKeyword.Null) Size = one.resolvedStyle.fontSize;
            if (one.style.unityFontDefinition.keyword == StyleKeyword.Null) _font = one.resolvedStyle.unityFontDefinition;
            if (Size <= 0 || !one.customStyle.TryGetValue(LineHeight, out var line)) return;
            Line = line;
            Spacing = one.customStyle.TryGetValue(LetterSpacing, out var spacing) ? spacing : 0;
            one.customStyle.TryGetValue(Family, out var family);
            one.customStyle.TryGetValue(Cut, out var cut);
            // An outline reaches as far as there is room around the letters in the picture of them.
            var around = Mathf.Max(Around, Mathf.CeilToInt(one.resolvedStyle.unityTextOutlineWidth / Size * Sampled) + 1);
            var font = Get(_font, family, cut, Line / Size, Spacing / Size, around);
            if (font != null) one.style.unityFontDefinition = FontDefinition.FromSDFFont(font);
        }

        /// <summary>`line`, `spacing`: as shares of the size of the letters.</summary>
        static FontAsset Get(FontDefinition font, string family, string cut, float line, float spacing, int around)
        {
            var source = font.fontAsset != null ? (UnityEngine.Object)font.fontAsset : font.font;
            var key = (source, family, cut, Mathf.RoundToInt(line * 1000), Mathf.RoundToInt(spacing * 10000), around);
            if (Made.TryGetValue(key, out var made) && made != null) return made;
            made = Installed(family, cut, around);
            if (made == null) made = Copied(font, around);
            if (made == null) return null;
            made.name = $"{made.name} {line:0.##}";
            made.hideFlags = HideFlags.HideAndDontSave;
            var face = made.faceInfo;
            var height = line * face.pointSize;
            var middle = (face.ascentLine + face.descentLine) / 2;
            face.lineHeight = height;
            face.ascentLine = middle + height / 2;
            face.descentLine = middle - height / 2;
            made.faceInfo = face;
            made.regularStyleSpacing += spacing * 100;
            return Made[key] = made;
        }

        /// <summary>One that takes up letters as they are needed cannot share its picture of them, so it is made from its file again.</summary>
        static FontAsset Copied(FontDefinition font, int around)
        {
            var file = font.fontAsset != null && font.fontAsset.atlasPopulationMode == AtlasPopulationMode.Dynamic ? font.fontAsset.sourceFontFile : font.font;
            return file != null ? FontAsset.CreateFontAsset(file, Sampled, around, GlyphRenderMode.SDFAA, Atlas, Atlas) : font.fontAsset != null ? UnityEngine.Object.Instantiate(font.fontAsset) : null;
        }

        static FontAsset Installed(string family, string cut, int around)
        {
            if (string.IsNullOrEmpty(family) || Missing.Contains(family + "/" + cut)) return null;
            var found = FontAsset.CreateFontAsset(family, cut, Sampled, around, GlyphRenderMode.SDFAA);
            if (found == null && Missing.Add(family + "/" + cut))
                Debug.LogWarning($"The font {family} {cut} is not installed on this computer, so its texts are shown in another one. It is not part of the game because its licence does not allow that.");
            return found;
        }
    }
}
