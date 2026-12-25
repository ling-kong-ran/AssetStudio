using System;
using System.Globalization;
using UnityEngine;
using UnityEngine.UIElements;

namespace AssetStudio.Ui
{
    /// <summary>A toggle that can belong to a group, of which only one is on. Clicking the one that is on leaves it on.</summary>
    [UxmlElement]
    public partial class StudioToggle : Toggle
    {
        [UxmlAttribute] public string group { get; set; }

        public StudioToggle()
        {
            this.RegisterValueChangedCallback(change =>
            {
                if (change.target != this || !change.newValue || string.IsNullOrEmpty(group) || panel == null) return;
                VisualElement document = this;
                while (document.hierarchy.parent != null && document.hierarchy.parent != panel.visualTree) document = document.hierarchy.parent;
                document.Query<StudioToggle>().Where(other => other != this && other.group == group && other.value).ForEach(other => other.value = false);
            });
        }

        protected override void ToggleValue()
        {
            if (string.IsNullOrEmpty(group) || !value) base.ToggleValue();
        }
    }

    /// <summary>A slider whose value moves in steps. Keyboard and pad move it by one step, or by a twentieth of its range without one.</summary>
    [UxmlElement]
    public partial class StudioSlider : Slider
    {
        /// <summary>0: any value.</summary>
        [UxmlAttribute] public float step { get; set; }

        public StudioSlider()
        {
            fill = true;
            // USS sees :active only on what was pressed, which is a part inside.
            RegisterCallback<PointerDownEvent>(_ => SetActivePseudoState(enabledInHierarchy), TrickleDown.TrickleDown);
            RegisterCallback<PointerUpEvent>(_ => SetActivePseudoState(false), TrickleDown.TrickleDown);
            RegisterCallback<PointerCaptureOutEvent>(_ => SetActivePseudoState(false), TrickleDown.TrickleDown);
            RegisterCallback<PointerCancelEvent>(_ => SetActivePseudoState(false), TrickleDown.TrickleDown);
            RegisterCallback<NavigationMoveEvent>(Move, TrickleDown.TrickleDown);
        }

        public override float value
        {
            get => base.value;
            set => base.value = step > 0 ? Mathf.Clamp(lowValue + Mathf.Round((value - lowValue) / step) * step, lowValue, highValue) : value;
        }

        /// <summary>1 or -1 for a direction in which the value changes, 0 for one that leads to another control.</summary>
        internal int Along(NavigationMoveEvent.Direction direction)
        {
            var way = direction switch
            {
                NavigationMoveEvent.Direction.Right when this.direction == SliderDirection.Horizontal => 1,
                NavigationMoveEvent.Direction.Left when this.direction == SliderDirection.Horizontal => -1,
                NavigationMoveEvent.Direction.Up when this.direction == SliderDirection.Vertical => 1,
                NavigationMoveEvent.Direction.Down when this.direction == SliderDirection.Vertical => -1,
                _ => 0,
            };
            return inverted ? -way : way;
        }

        void Move(NavigationMoveEvent move)
        {
            var way = Along(move.direction);
            if (way == 0) return;
            value += way * (step > 0 ? step : (highValue - lowValue) / 20);
            move.StopImmediatePropagation();
            focusController?.IgnoreEvent(move);
        }
    }

    /// <summary>A progress bar that can grow to every side and hold other elements. At its lowest value it shows no bar at all.</summary>
    [UxmlElement]
    public partial class StudioProgress : ProgressBar
    {
        public enum Side { Right, Left, Up, Down }

        readonly VisualElement _bar = new() { pickingMode = PickingMode.Ignore };
        Side _toward;

        [UxmlAttribute]
        public Side toward { get => _toward; set { _toward = value; Show(); } }

        public StudioProgress()
        {
            var room = new VisualElement { pickingMode = PickingMode.Ignore };
            var track = new VisualElement { pickingMode = PickingMode.Ignore };
            AddToClassList("studio-progress");
            room.AddToClassList("studio-progress__room");
            track.AddToClassList("studio-progress__track");
            _bar.AddToClassList("studio-progress__bar");
            room.Add(track);
            room.Add(_bar);
            hierarchy.Add(room);
            this.Q(className: progressUssClassName).RegisterCallback<GeometryChangedEvent>(_ => Show());
            Show();
        }

        public override float value
        {
            get => base.value;
            set { base.value = value; Show(); }
        }

        void Show()
        {
            var part = Mathf.InverseLerp(lowValue, highValue, value);
            var upright = _toward is Side.Up or Side.Down;
            _bar.style.display = part > 0 ? DisplayStyle.Flex : DisplayStyle.None;
            _bar.style.left = _toward is Side.Left ? StyleKeyword.Auto : 0;
            _bar.style.right = _toward is Side.Left ? 0 : StyleKeyword.Auto;
            _bar.style.top = _toward is Side.Up ? StyleKeyword.Auto : 0;
            _bar.style.bottom = _toward is Side.Up ? 0 : StyleKeyword.Auto;
            _bar.style.width = Length.Percent(upright ? 100 : part * 100);
            _bar.style.height = Length.Percent(upright ? part * 100 : 100);
        }
    }

    /// <summary>A text field whose placeholder has a translation, with the distances of a StudioText.</summary>
    [UxmlElement]
    public partial class StudioInput : TextField, ITranslated
    {
        [UxmlAttribute] public string textKey { get; set; }
        readonly Lettering _lettering = new();
        string _original;

        public StudioInput()
        {
            RegisterCallback<CustomStyleResolvedEvent>(_ => _lettering.Apply(this));
            // It has one line, so all but left and right leads to other controls, also with a keyboard, of which the text would keep it.
            RegisterCallback<NavigationMoveEvent>(move =>
            {
                if (move.direction is not (NavigationMoveEvent.Direction.Left or NavigationMoveEvent.Direction.Right)) move.StopPropagation();
            }, TrickleDown.TrickleDown);
        }

        public void Translate(string text, CultureInfo culture)
        {
            _original ??= textEdition.placeholder;
            textEdition.placeholder = text ?? _original;
        }
    }
}
