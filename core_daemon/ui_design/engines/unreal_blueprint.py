"""Widget blueprints of Unreal as the plugin builds them (StudioInterface.h below bridges/vfx/unreal): a tree of
widgets, and components as blueprints of their own, whose variables hold what is different from one use to the next."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator

UMG, STUDIO = "/Script/UMG.", "/Script/AssetStudioUi."
ROOT = "\uffffroot"  # the folder of the assets, by a character that no text of a person has (see `written`)

# What a widget has where nothing is said, for properties that one use of a component says and another does not.
UNSAID: dict[str, Any] = {
    "RenderOpacity": 1.0, "RenderTransform": {"Translation": {"X": 0.0, "Y": 0.0}, "Angle": 0.0}, "Clipping": "Inherit", "bIsEnabled": True, "Justification": "Left",
    "AutoWrapText": False, "WrapTextAt": 0.0, "TextOverflowPolicy": "Clip", "MostLines": 0, "bShrink": False, "CheckedState": "Unchecked", "Group": "None", "MostCharacters": 0,
    "bClipRound": False, "Follow": "Nothing", "States": {"Changes": [], "Seconds": 0.0, "Ease": "Out"},
}

# Members of the widget every screen is, in Unreal 5.8 (TakenNames of the plugin lists them): no widget in it can have one of these names.
TAKEN = frozenset("""
AccessibleBehavior AccessibleSummaryBehavior AccessibleSummaryText AccessibleSummaryTextDelegate AccessibleText AccessibleTextDelegate AccessibleWidgetData
ActiveSequencePlayers AddExtension AddToPlayerScreen AddToViewport AnimationCallbacks AnimationTickManager ApplySettings
bAutomaticallyRegisterInputOnConstruction bCanChildrenBeAccessible bCreatedByConstructionScript bExpandedInDesigner bHasScriptImplementedPaint
bHasScriptImplementedTick bHiddenInDesigner BindToAnimationEvent BindToAnimationFinished BindToAnimationStarted bIsEnabled bIsEnabledDelegate bIsFocusable
bIsVariable bIsVolatile bLockedInDesigner bOverride_Cursor bOverrideAccessibleDefaults bScaled bStopAction bWrappedByComponent CancelLatentActions
CategoryName Clipping ColorAndOpacity ColorAndOpacityDelegate Construct Cursor DesignerFlags DesignSizeMode DesignTimeSize DesiredFocusWidget Destruct
DisplayLabel ExecuteUbergraph Extensions FindWidget FirstFocus FlowDirectionPreference FlushAnimations ForceLayoutPrepass ForceVolatile ForegroundColor
ForegroundColorDelegate GenerateWidgetForObject__DelegateSignature GenerateWidgetForString__DelegateSignature GetAccessibleSummaryText GetAccessibleText
GetAlignmentInViewport GetAnchorsInViewport GetAnimationCurrentTime GetBool__DelegateSignature GetCachedGeometry GetCheckBoxState__DelegateSignature
GetClipping GetDesiredSize GetExtension GetExtensions GetFloat__DelegateSignature GetGameInstance GetInt32__DelegateSignature GetIsEnabled GetIsVisible
GetLinearColor__DelegateSignature GetMouseCursor__DelegateSignature GetOrAddExtension GetOwningLocalPlayer GetOwningPlayer GetOwningPlayerCameraManager
GetOwningPlayerPawn GetPaintSpaceGeometry GetParent GetRenderOpacity GetRenderTransformAngle GetSlateBrush__DelegateSignature GetSlateColor__DelegateSignature
GetSlateVisibility__DelegateSignature GetText__DelegateSignature GetTickSpaceGeometry GetVisibility GetWidget__DelegateSignature HasAnyUserFocus
HasFocusedDescendants HasKeyboardFocus HasMouseCapture HasMouseCaptureByUser HasUserFocus HasUserFocusedDescendants InputComponent
InvalidateLayoutAndVolatility IsAnimationPlaying IsAnimationPlayingForward IsAnyAnimationPlaying IsHovered IsInteractable IsInViewport
IsListeningForInputAction IsPlayingAnimation IsRendered IsVisible K2_AddFieldValueChangedDelegate K2_BroadcastFieldValueChanged
K2_RemoveFieldValueChangedDelegate Links ListenForInputAction NamedSlotBindings NativeBindings Navigation OnAddedToFocusPath OnAnalogValueChanged
OnAnimationFinished OnAnimationStarted OnDragCancelled OnDragDetected OnDragEnter OnDragLeave OnDragOver OnDrop OnFocusLost OnFocusReceived OnInitialized
OnKeyChar OnKeyDown OnKeyUp OnMotionDetected OnMouseButtonDoubleClick OnMouseButtonDown OnMouseButtonUp OnMouseCaptureLost OnMouseEnter OnMouseLeave
OnMouseMove OnMouseWheel OnPaint OnPointerEvent__DelegateSignature OnPreviewKeyDown OnPreviewMouseButtonDown OnRemovedFromFocusPath OnReply__DelegateSignature
OnTouchEnded OnTouchFirstMove OnTouchForceChanged OnTouchGesture OnTouchMoved OnTouchStarted OnVisibilityChanged Padding PaletteCategory PauseAnimation
PixelSnapping PlayAnimation PlayAnimationForward PlayAnimationReverse PlayAnimationTimeRange PlaySound PreConstruct PreviewBackground Priority
QueuedWidgetAnimationTransitions QueuePauseAnimation QueuePlayAnimation QueuePlayAnimationForward QueuePlayAnimationReverse QueuePlayAnimationTimeRange
QueueStopAllAnimations QueueStopAnimation RectOf RegisterInputComponent RemoveExtension RemoveExtensions RemoveFromParent RemoveFromViewport RenderOpacity
RenderTransform RenderTransformPivot ResetCursor ReverseAnimation SetAlignmentInViewport SetAllNavigationRules SetAnchorsInViewport SetAnimationCurrentTime
SetClipping SetColorAndOpacity SetCursor SetDesiredFocusWidget SetDesiredSizeInViewport SetFocus SetForegroundColor SetInputActionBlocking
SetInputActionPriority SetIsEnabled SetKeyboardFocus SetNavigationRule SetNavigationRuleBase SetNavigationRuleCustom SetNavigationRuleCustomBoundary
SetNavigationRuleExplicit SetNumLoopsToPlay SetOwningPlayer SetPadding SetPlaybackSpeed SetPositionInViewport SetRenderOpacity SetRenderScale SetRenderShear
SetRenderTransform SetRenderTransformAngle SetRenderTransformPivot SetRenderTranslation Settings SetToolTip SetToolTipText SetUserFocus SetVisibility Sizes
Slot StopAllAnimations StopAnimation StopAnimationsAndLatentActions StopListeningForAllInputActions StopListeningForInputAction StoppedSequencePlayers
SupportsKeyboardFocus Texts Tick TickFrequency ToolTipText ToolTipTextDelegate ToolTipWidget ToolTipWidgetDelegate UnbindAllFromAnimationFinished
UnbindAllFromAnimationStarted UnbindFromAnimationFinished UnbindFromAnimationStarted UnregisterInputComponent Visibility VisibilityDelegate WidgetTree
""".split())


@dataclass(eq=False)
class Item:
    """A widget. `slot`: what the panel around it knows about it."""
    cls: str
    props: dict[str, Any] = field(default_factory=dict)
    children: list[Item] = field(default_factory=list)
    slot: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    tail: str = ""  # one that only helps another widget has the name of that one with this behind it
    id: str | None = None  # the node of the document
    part: str | None = None  # the component this is one use of
    inner: str = ""  # its name inside of that component
    code: bool = False  # the game's code finds it
    hidden: bool = False
    label: str | None = None

    def walk(self) -> Iterator[Item]:
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass(frozen=True)
class At:
    """In a property: the name of a widget, as seen from the blueprint."""
    item: Item


def asset(path: str) -> str:
    """Name under which other assets refer to it."""
    return f"{ROOT}/{path}.{path.rpartition('/')[2]}"


def written(job: dict[str, Any]) -> bytes:
    """The file for the plugin, which puts the folder of the assets wherever {root} stands. A text that says {root} keeps it."""
    return json.dumps(job, ensure_ascii=False, separators=(",", ":")).replace("{root}", "\\u007broot}").replace(ROOT, "{root}").encode()


class Names:
    """Names that are used once each; Unreal takes upper and lower case for the same."""

    def __init__(self, taken=()):
        self.taken = {one.casefold() for one in taken}

    def of(self, wanted: str) -> str:
        name = next(one for one in (wanted, *(f"{wanted}_{i}" for i in range(2, len(self.taken) + 3))) if one.casefold() not in self.taken)
        self.taken.add(name.casefold())
        return name


class Blueprint:
    """`parts`: the blueprints of the components that may stand in it."""

    def __init__(self, path: str, root: Item, parts: dict[str, Blueprint]):
        self.path, self.root, self.parts = path, root, parts
        self.names = Names([*TAKEN, "None"])  # which is how Unreal writes that something has no name
        self.paths: dict[int, str] = {}  # of the items, by identity
        self.uses: dict[int, tuple[Blueprint, str, dict[str, Any]]] = {}
        self.variables: dict[tuple[str, str, bool], str] = {}  # widget, property, whether it is one of its slot
        self._name(root, root.inner or root.name)
        self.tree = self._written(root)
        self.places = {item.id: self.paths[id(item)] for item in root.walk() if item.id is not None}

    def asset(self, **more) -> dict[str, Any]:
        rows = [{"name": name, "widget": widget, "property": prop, "slot": slot, "category": widget} for (widget, prop, slot), name in self.variables.items()]
        return {"kind": "widget", "path": f"{ROOT}/{self.path}", "tree": self.tree, "variables": rows, **more}

    def _name(self, item: Item, wanted: str):
        self.paths[id(item)] = self.names.of(wanted)
        for child in item.children:
            part = self.parts.get(child.part)
            made = Blueprint(part.path, child, self.parts) if part else None
            changed = part.difference(made) if part else None
            if changed is None:
                self._name(child, child.name)
                continue
            here = self.names.of(child.name)
            self.uses[id(child)] = part, here, changed
            self.paths |= {inner: f"{here}/{path}" for inner, path in made.paths.items()}

    def _written(self, item: Item) -> dict[str, Any]:
        more: dict[str, Any] = {"label": item.label} if item.label else {}
        hidden = {}
        if item is not self.root:
            more |= {"slot": self._resolved(item.slot)} if item.slot else {}
            hidden = {"Visibility": "Collapsed"} if item.hidden else {}
        if id(item) in self.uses:
            part, name, changed = self.uses[id(item)]
            return {"class": f"{asset(part.path)}_C", "name": name, "variable": any(one.code for one in item.walk()), "props": {"Visibility": "SelfHitTestInvisible", **changed, **hidden}, **more}
        return {"class": item.cls, "name": self.paths[id(item)], "variable": item.code, "props": {**self._resolved(item.props), **hidden}, **more,
                **({"children": [self._written(child) for child in item.children]} if item.children else {})}

    def _resolved(self, value: Any) -> Any:
        if isinstance(value, At):
            return self.paths[id(value.item)]
        if isinstance(value, dict):
            return {name: self._resolved(one) for name, one in value.items()}
        return [self._resolved(one) for one in value] if isinstance(value, list) else value

    def difference(self, other: Blueprint) -> dict[str, Any] | None:
        """The variables of this one with the values that make it look like the other one, None when that takes other widgets."""
        found: list[tuple[str, str, bool, Any]] = []

        def compare(one, two):
            if (one["class"], one["name"], len(one.get("children", ()))) != (two["class"], two["name"], len(two.get("children", ()))):
                return False
            for group in ("props", "slot"):
                mine, theirs = one.get(group, {}), two.get(group, {})
                for prop in dict.fromkeys([*mine, *theirs]):
                    if prop in mine and prop in theirs and mine[prop] == theirs[prop]:
                        continue
                    if prop not in theirs and prop not in UNSAID:
                        return False
                    found.append((one["name"], prop, group == "slot", theirs[prop] if prop in theirs else UNSAID[prop]))
            return all(compare(*pair) for pair in zip(one.get("children", ()), two.get("children", ())))

        return {self._variable(widget, prop, slot): value for widget, prop, slot, value in found} if compare(self.tree, other.tree) else None

    def _variable(self, widget: str, prop: str, slot: bool) -> str:
        key = widget, prop, slot
        if key not in self.variables:
            said = prop[1:] if prop[0] == "b" and prop[1:2].isupper() else prop
            self.variables[key] = self.names.of(f"{widget}_{'Slot_' if slot else ''}{said}")
        return self.variables[key]
