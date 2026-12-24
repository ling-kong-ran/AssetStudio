using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.UIElements;

namespace AssetStudio.Ui
{
    /// <summary>
    /// A box that is as large as what lies in it, although its children lie freely over each other (position: absolute), which
    /// for USS take no room. The children get their places from their own styles, or from a box derived from this one. The class
    /// studio-fill-x or studio-fill-y is for a child that takes the size of the box, studio-part for one that is only drawn.
    /// </summary>
    [UxmlElement]
    public partial class StudioStack : VisualElement
    {
        readonly VisualElement _room = new() { name = "studio-room", pickingMode = PickingMode.Ignore };
        readonly HashSet<VisualElement> _known = new();

        public StudioStack()
        {
            _room.AddToClassList("studio-room");
            hierarchy.Add(_room);
            RegisterCallback<GeometryChangedEvent>(_ => Arrange());
            RegisterCallback<AttachToPanelEvent>(_ => Arrange());
        }

        /// <summary>The children that are shown.</summary>
        List<VisualElement> Cells => Children().Where(child => child != _room && !child.ClassListContains("studio-part") && child.resolvedStyle.display != DisplayStyle.None).ToList();

        void Watch(VisualElement one)
        {
            if (_known.Add(one)) one.RegisterCallback<GeometryChangedEvent>(_ => Arrange());
        }

        void Arrange()
        {
            if (panel == null) return;
            foreach (var child in Children())
                if (child == _room) continue;
                else if (Fills(child, 0) || Fills(child, 1)) child.Query().ForEach(Watch);  // its own size does not follow what is in it
                else Watch(child);
            var size = Place(Cells);
            _room.style.width = size.x;
            _room.style.height = size.y;
        }

        /// <summary>Puts the children into their places and returns the room they need inside of the padding.</summary>
        protected virtual Vector2 Place(List<VisualElement> cells)
        {
            var size = Vector2.zero;
            foreach (var cell in cells) size = Vector2.Max(size, Natural(cell));
            return size;
        }

        /// <summary>The size of a child. A side that takes the size of the box counts with what lies in the child.</summary>
        protected static Vector2 Natural(VisualElement cell) => new(Natural(cell, 0), Natural(cell, 1));

        protected static float Natural(VisualElement cell, int axis) => Fills(cell, axis) ? Content(cell, axis) : Size(cell, axis);

        protected static bool Fills(VisualElement cell, int axis) => cell.ClassListContains(axis == 0 ? "studio-fill-x" : "studio-fill-y");

        static float Size(VisualElement one, int axis) => float.IsNaN(one.layout.width) ? 0 : one.layout.size[axis];

        static float Content(VisualElement one, int axis)
        {
            if (one is TextElement words) return words.MeasureTextSize(words.text, 0, MeasureMode.Undefined, 0, MeasureMode.Undefined)[axis];
            var box = one.resolvedStyle;
            var along = box.flexDirection is FlexDirection.Row or FlexDirection.RowReverse == (axis == 0);
            float needs = 0;
            foreach (var child in one.Children())
            {
                var its = child.resolvedStyle;
                if (its.position == Position.Absolute || its.display == DisplayStyle.None) continue;
                var size = (along ? its.flexGrow > 0 : its.alignSelf == Align.Stretch) ? Content(child, axis) : Size(child, axis);
                size += axis == 0 ? its.marginLeft + its.marginRight : its.marginTop + its.marginBottom;
                needs = along ? needs + size : Mathf.Max(needs, size);
            }
            return needs + (axis == 0 ? box.paddingLeft + box.paddingRight + box.borderLeftWidth + box.borderRightWidth : box.paddingTop + box.paddingBottom + box.borderTopWidth + box.borderBottomWidth);
        }
    }

    /// <summary>
    /// Children in columns. A column is as wide as its widest child, or gets an equal share of the free space when a child in it has
    /// the class studio-fill-x; the same goes for lines and studio-fill-y. The classes studio-x-start, -center, -end and studio-y-…
    /// put one child elsewhere in its cell than `justify` and `align` say.
    /// </summary>
    [UxmlElement]
    public partial class StudioGrid : StudioStack
    {
        public enum Side { Start, Center, End }

        [UxmlAttribute] public int columns { get; set; } = 1;
        [UxmlAttribute] public float columnGap { get; set; }
        [UxmlAttribute] public float rowGap { get; set; }
        [UxmlAttribute] public Side justify { get; set; }
        [UxmlAttribute] public Side align { get; set; }

        protected override Vector2 Place(List<VisualElement> cells)
        {
            var count = Mathf.Max(1, columns);
            var wide = Tracks(cells, count, i => i % count, 0, contentRect.width, columnGap);
            var high = Tracks(cells, (cells.Count + count - 1) / count, i => i / count, 1, contentRect.height, rowGap);
            for (var i = 0; i < cells.Count; i++)
            {
                cells[i].style.position = Position.Absolute;
                Put(cells[i], 0, wide[i % count], justify);
                Put(cells[i], 1, high[i / count], align);
            }
            return new Vector2(Needs(wide), Needs(high));
        }

        struct Track { public float At, Size, Least; }

        static float Needs(Track[] tracks) => tracks.Length == 0 ? 0 : tracks[^1].Least;

        static Track[] Tracks(List<VisualElement> cells, int count, Func<int, int> of, int axis, float room, float gap)
        {
            var tracks = new Track[count];
            var fills = new bool[count];
            for (var i = 0; i < cells.Count; i++)
            {
                var at = of(i);
                fills[at] |= Fills(cells[i], axis);
                tracks[at].Size = Mathf.Max(tracks[at].Size, Natural(cells[i], axis));
            }
            // Those that share the space are all as large as the one that needs most of it, or as there is room for.
            var widest = 0f;
            for (var i = 0; i < count; i++) if (fills[i]) widest = Mathf.Max(widest, tracks[i].Size);
            var gaps = gap * Mathf.Max(0, count - 1);
            var free = room - gaps;
            for (var i = 0; i < count; i++) free -= fills[i] ? 0 : tracks[i].Size;
            var share = room > 0 ? Mathf.Max(0, free) / Mathf.Max(1, fills.Count(one => one)) : widest;
            float edge = 0, least = 0;
            for (var i = 0; i < count; i++)
            {
                least += fills[i] ? widest : tracks[i].Size;
                if (fills[i]) tracks[i].Size = share;
                tracks[i].At = edge;
                tracks[i].Least = least;
                edge += tracks[i].Size + gap;
                least += gap;
            }
            return tracks;
        }

        void Put(VisualElement cell, int axis, Track track, Side side)
        {
            foreach (Side one in Enum.GetValues(typeof(Side)))
                if (cell.ClassListContains($"studio-{"xy"[axis]}-{one.ToString().ToLowerInvariant()}")) side = one;
            var fills = Fills(cell, axis);
            var at = axis == 0 ? resolvedStyle.paddingLeft : resolvedStyle.paddingTop;
            at += track.At + (fills || side == Side.Start ? 0 : (track.Size - Natural(cell, axis)) * (side == Side.Center ? 0.5f : 1));
            if (axis == 0) cell.style.left = at;
            else cell.style.top = at;
            if (!fills) return;
            if (axis == 0) cell.style.width = track.Size;
            else cell.style.height = track.Size;
        }
    }

    /// <summary>
    /// A gradient that keeps its angle in a box of any size. Its picture has the gradient at 45° in the middle half of the diagonal
    /// of a square, and is laid over the box so large that this becomes the angle --studio-angle.
    /// </summary>
    [UxmlElement]
    public partial class StudioBlend : VisualElement
    {
        static readonly CustomStyleProperty<float> Angle = new("--studio-angle");
        float _angle;

        public StudioBlend()
        {
            RegisterCallback<CustomStyleResolvedEvent>(_ =>
            {
                _angle = customStyle.TryGetValue(Angle, out var angle) ? angle * Mathf.Deg2Rad : 0;
                Lay();
            });
            RegisterCallback<GeometryChangedEvent>(_ => Lay());
        }

        void Lay()
        {
            var (across, down) = (Mathf.Abs(Mathf.Cos(_angle)), Mathf.Abs(Mathf.Sin(_angle)));
            var length = layout.width * across + layout.height * down;
            // Along an axis it is a picture that covers the box, as the style sheet has it.
            if (across < 0.001f || down < 0.001f || !(length > 0)) style.backgroundSize = StyleKeyword.Null;
            else style.backgroundSize = new BackgroundSize(new Length(length / across), new Length(length / down));
        }
    }
}
