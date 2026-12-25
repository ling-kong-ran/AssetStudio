#include "StudioControls.h"

#include "Blueprint/WidgetTree.h"
#include "Components/ButtonSlot.h"
#include "Fonts/FontMeasure.h"
#include "Framework/Application/SlateApplication.h"
#include "Rendering/DrawElements.h"
#include "StudioWidget.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SEditableText.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Notifications/SProgressBar.h"

namespace
{
	FSlateBrush Nothing()
	{
		FSlateBrush Brush;
		Brush.DrawAs = ESlateBrushDrawType::NoDrawType;
		return Brush;
	}

	FStudioFace FaceOf(const FSlateBrush& Edge, const FStudioShadow& Shadow)
	{
		FStudioFace Face;
		Face.Edge = Edge;
		Face.Shadow = Shadow;
		return Face;
	}

	/** A Slate control with the look and the size of its UMG widget. */
	template <typename TBase>
	class TStudioControl : public TBase
	{
	public:
		TFunction<void()> Stepped;
		const FStudioLook* Look = nullptr;
		const FStudioSize* Limits = nullptr;

		/** The look and size are those of the UMG widget, which lives longer than this one. */
		void Begin(const FStudioLook& InLook, const FStudioSize& InLimits, TFunction<void()> InStepped)
		{
			Look = &InLook;
			Limits = &InLimits;
			Stepped = MoveTemp(InStepped);
			this->SetCanTick(true);
		}

		virtual void Tick(const FGeometry& Geometry, const double Time, const float Delta) override
		{
			TBase::Tick(Geometry, Time, Delta);
			Stepped();
		}

		virtual FVector2D ComputeDesiredSize(float Scale) const override { return Limits->Of(TBase::ComputeDesiredSize(Scale)); }

		uint8 States(bool bPressed, bool bSelected, bool bAlways = false) const { return FStudioLook::StatesOf(*this, bAround, bPressed, bSelected, bAlways); }

		/** The engine's dashes are for controls that show the focus in no other way. */
		virtual const FSlateBrush* GetFocusBrush() const override
		{
			return Look->HasLookFor(EStudioState::Focused) ? nullptr : TBase::GetFocusBrush();
		}

	protected:
		FStudioPainter Painter;
		mutable bool bAround = true;  // Slate says whether what a widget lies in is enabled only while it paints
	};

	/** One that shows the face of its look instead of its style. What is inside is painted as it is: how it looks while the
	 *  control cannot be used is for the look to say. */
	template <typename TBase>
	class TStudioFrame : public TStudioControl<TBase>
	{
	public:
		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& Geometry, const FSlateRect& Culling, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& InStyle, bool bParentEnabled) const override
		{
			this->bAround = bParentEnabled;
			FStudioFace Face = this->Look->Shown;
			Face.Fill.TintColor = Face.Fill.TintColor.GetSpecifiedColor() * FillTint(InStyle);
			Layer = this->Painter.Paint(Out, Layer, Geometry, Face, InStyle.GetColorAndOpacityTint());
			FArrangedChildren Inside(EVisibility::Visible);
			this->ArrangeChildren(Geometry, Inside);
			FWidgetStyle Within = FWidgetStyle(InStyle).BlendColorAndOpacityTint(this->GetColorAndOpacity());
			Within.SetForegroundColor(this->GetForegroundColor());
			int32 Last = Layer;
			for (int32 I = 0; I < Inside.Num(); ++I)
			{
				Last = FMath::Max(Last, Inside[I].Widget->Paint(Args.WithNewParent(this), Inside[I].Geometry, Culling, Out, Layer + 1, Within, true));
			}
			return Last;
		}

	protected:
		/** The color that the game gives the control besides its style. */
		virtual FLinearColor FillTint(const FWidgetStyle& InStyle) const { return FLinearColor::White; }
	};

	class SStudioButton : public TStudioFrame<SButton>
	{
		virtual FLinearColor FillTint(const FWidgetStyle& InStyle) const override { return GetBorderBackgroundColor().GetColor(InStyle); }
	};

	using SStudioToggle = TStudioFrame<SCheckBox>;

	class SStudioInput : public TStudioFrame<SEditableTextBox>
	{
	public:
		void SetHintOpacity(float Value) { EditableText->SetHintTextOpacity(Value); }
	};

	/** The style of a toggle that is only its content. */
	const FCheckBoxStyle& Bare()
	{
		static const FCheckBoxStyle Style = []
		{
			FCheckBoxStyle Out;
			const FSlateBrush Empty = Nothing();
			Out.SetCheckBoxType(ESlateCheckBoxType::ToggleButton).SetPadding(FMargin(0));
			Out.SetUncheckedImage(Empty).SetUncheckedHoveredImage(Empty).SetUncheckedPressedImage(Empty).SetCheckedImage(Empty).SetCheckedHoveredImage(Empty).SetCheckedPressedImage(Empty);
			Out.SetUndeterminedImage(Empty).SetUndeterminedHoveredImage(Empty).SetUndeterminedPressedImage(Empty);
			Out.SetBackgroundImage(Empty).SetBackgroundHoveredImage(Empty).SetBackgroundPressedImage(Empty);
			return Out;
		}();
		return Style;
	}
}

// ------------------------------------------------------------------------------------------------------------ rail
float FStudioRail::Length(FVector2f Size) const
{
	return FMath::Max(0.f, IsUpright() ? Size.Y - Padding.Top - Padding.Bottom : Size.X - Padding.Left - Padding.Right);
}

FGeometry FStudioRail::Piece(const FGeometry& Control, float Start, float PieceLength, float Across) const
{
	const FVector2f Size = FVector2f(Control.GetLocalSize());
	const float Long = Length(Size), Room = FMath::Max(0.f, IsUpright() ? Size.X - Padding.Left - Padding.Right : Size.Y - Padding.Top - Padding.Bottom);
	const float Thick = Across > 0 ? Across : Thickness > 0 ? Thickness : Room;
	const float Side = (Room - Thick) / 2;
	const float From = Toward == EStudioToward::Left || Toward == EStudioToward::Up ? Long - Start - PieceLength : Start;
	const FVector2f Place = IsUpright() ? FVector2f(Padding.Left + Side, Padding.Top + From) : FVector2f(Padding.Left + From, Padding.Top + Side);
	return Control.MakeChild(IsUpright() ? FVector2f(Thick, PieceLength) : FVector2f(PieceLength, Thick), FSlateLayoutTransform(Place));
}

float FStudioRail::Along(const FGeometry& Control, FVector2f Local) const
{
	const float Place = IsUpright() ? Local.Y - Padding.Top : Local.X - Padding.Left;
	return Toward == EStudioToward::Left || Toward == EStudioToward::Up ? Length(FVector2f(Control.GetLocalSize())) - Place : Place;
}

// ------------------------------------------------------------------------------------------------------------ button
UStudioButton::UStudioButton()
{
	Edge = Nothing();
}

TSharedRef<SWidget> UStudioButton::RebuildWidget()
{
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	const TSharedRef<SStudioButton> Made = SNew(SStudioButton)
		.OnClicked(BIND_UOBJECT_DELEGATE(FOnClicked, SlateHandleClicked))
		.OnPressed(BIND_UOBJECT_DELEGATE(FSimpleDelegate, SlateHandlePressed))
		.OnReleased(BIND_UOBJECT_DELEGATE(FSimpleDelegate, SlateHandleReleased))
		.OnHovered_UObject(this, &ThisClass::SlateHandleHovered)
		.OnUnhovered_UObject(this, &ThisClass::SlateHandleUnhovered)
		.ButtonStyle(&WidgetStyle)
		.ClickMethod(ClickMethod)
		.TouchMethod(TouchMethod)
		.PressMethod(PressMethod)
		.IsFocusable(IsFocusable);
PRAGMA_ENABLE_DEPRECATION_WARNINGS
	Made->Begin(Look, Size, [This = TWeakObjectPtr<UStudioButton>(this)] { if (This.IsValid()) This->Step(); });
	MyButton = Made;
	if (GetChildrenCount() > 0) Cast<UButtonSlot>(GetContentSlot())->BuildSlot(Made);
	return Made;
}

void UStudioButton::AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector)
{
	CastChecked<UStudioButton>(InThis)->Look.AddReferencedObjects(Collector);
	Super::AddReferencedObjects(InThis, Collector);
}

void UStudioButton::SynchronizeProperties()
{
	Super::SynchronizeProperties();
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	const FSlateBrush& Normal = WidgetStyle.Normal;
	Look.Start(*this, States, Normal, FaceOf(Edge, Shadow), {{EStudioState::Hover, &WidgetStyle.Hovered, &Normal}, {EStudioState::Pressed, &WidgetStyle.Pressed, &Normal}, {EStudioState::Disabled, &WidgetStyle.Disabled, &Normal}});
PRAGMA_ENABLE_DEPRECATION_WARNINGS
	Step();
}

void UStudioButton::Step()
{
	if (MyButton && Look.Step(StaticCastSharedPtr<SStudioButton>(MyButton)->States(MyButton->IsPressed(), false))) MyButton->Invalidate(EInvalidateWidgetReason::Paint);
}

// ------------------------------------------------------------------------------------------------------------ toggle
UStudioToggle::UStudioToggle()
{
	Edge = Nothing();
}

TSharedRef<SWidget> UStudioToggle::RebuildWidget()
{
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	const TSharedRef<SStudioToggle> Made = SNew(SStudioToggle)
		.OnCheckStateChanged(BIND_UOBJECT_DELEGATE(FOnCheckStateChanged, Toggled))
		.Style(&Bare())
		.HAlign(HorizontalAlignment)
		.ClickMethod(ClickMethod)
		.TouchMethod(TouchMethod)
		.PressMethod(PressMethod)
		.IsFocusable(IsFocusable);
PRAGMA_ENABLE_DEPRECATION_WARNINGS
	Made->Begin(Look, Size, [This = TWeakObjectPtr<UStudioToggle>(this)] { if (This.IsValid()) This->Step(); });
	MyCheckbox = Made;
	if (GetChildrenCount() > 0) Made->SetContent(GetContentSlot()->Content ? GetContentSlot()->Content->TakeWidget() : SNullWidget::NullWidget);
	return Made;
}

void UStudioToggle::AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector)
{
	CastChecked<UStudioToggle>(InThis)->Look.AddReferencedObjects(Collector);
	Super::AddReferencedObjects(InThis, Collector);
}

void UStudioToggle::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	if (!MyCheckbox) return;
	MyCheckbox->SetStyle(&Bare());
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	const FCheckBoxStyle& Style = WidgetStyle;
PRAGMA_ENABLE_DEPRECATION_WARNINGS
	Look.Start(*this, States, Style.UncheckedImage, FaceOf(Edge, Shadow), {
		{EStudioState::Selected, &Style.CheckedImage, &Style.UncheckedImage},
		{EStudioState::Hover, &Style.UncheckedHoveredImage, &Style.UncheckedImage, false}, {EStudioState::Hover, &Style.CheckedHoveredImage, &Style.CheckedImage, true},
		{EStudioState::Pressed, &Style.UncheckedPressedImage, &Style.UncheckedImage, false}, {EStudioState::Pressed, &Style.CheckedPressedImage, &Style.CheckedImage, true}});
	bWasOn = IsChecked();
	Step();
}

void UStudioToggle::Toggled(ECheckBoxState Now)
{
	if (!Group.IsNone() && Now == ECheckBoxState::Unchecked)  // one of a group stays on
	{
		MyCheckbox->SetIsChecked(ECheckBoxState::Checked);
		return;
	}
	bWasOn = Now == ECheckBoxState::Checked;
	if (bWasOn) SwitchOthersOff();
	SlateOnCheckStateChangedCallback(Now);
}

void UStudioToggle::SwitchOthersOff()
{
	if (Group.IsNone()) return;
	TArray<const UUserWidget*> Left = {UStudioWidget::ScreenOf(*this)};
	while (!Left.IsEmpty())
	{
		const UUserWidget* Within = Left.Pop();
		if (!Within || !Within->WidgetTree) continue;
		Within->WidgetTree->ForEachWidget([&](UWidget* Widget)
		{
			if (const UUserWidget* Part = Cast<UUserWidget>(Widget); Part && !Part->IsA<UStudioScreen>()) Left.Add(Part);
			UStudioToggle* Other = Cast<UStudioToggle>(Widget);
			if (!Other || Other == this || Other->Group != Group || !Other->IsChecked()) return;
			Other->bWasOn = false;
			Other->SetIsChecked(false);
			Other->OnCheckStateChanged.Broadcast(false);
		});
	}
}

void UStudioToggle::Step()
{
	if (!MyCheckbox) return;
	const bool bOn = IsChecked();
	if (bOn && !bWasOn) SwitchOthersOff();  // the game switched it on
	bWasOn = bOn;
	if (Look.Step(StaticCastSharedPtr<SStudioToggle>(MyCheckbox)->States(MyCheckbox->IsPressed(), bOn))) MyCheckbox->Invalidate(EInvalidateWidgetReason::Paint);
}

// ------------------------------------------------------------------------------------------------------------ input
UStudioInput::UStudioInput()
{
	Edge = Nothing();
}

TSharedRef<SWidget> UStudioInput::RebuildWidget()
{
	const TSharedRef<SStudioInput> Made = SNew(SStudioInput)
		.Style(&WidgetStyle)
		.OnTextChanged(BIND_UOBJECT_DELEGATE(FOnTextChanged, HandleOnTextChanged))
		.OnTextCommitted(BIND_UOBJECT_DELEGATE(FOnTextCommitted, HandleOnTextCommitted))
		.OnCursorMovedWithSelection(BIND_UOBJECT_DELEGATE(FOnCursorMovedWithSelection, HandleOnCursorMovedWithSelection))
		.VirtualKeyboardType(EVirtualKeyboardType::AsKeyboardType(KeyboardType.GetValue()))
		.VirtualKeyboardOptions(VirtualKeyboardOptions)
		.VirtualKeyboardTrigger(VirtualKeyboardTrigger)
		.VirtualKeyboardDismissAction(VirtualKeyboardDismissAction)
		.Justification(GetJustification())
		.OverflowPolicy(GetTextOverflowPolicy())
		.OnKeyCharHandler(FOnKeyChar::CreateUObject(this, &UStudioInput::Typed))
		.Padding_UObject(this, &UStudioInput::Inset);
	Made->Begin(Look, Size, [This = TWeakObjectPtr<UStudioInput>(this)] { if (This.IsValid()) This->Step(); });
	MyEditableTextBlock = Made;
	return Made;
}

FReply UStudioInput::Typed(const FGeometry& Geometry, const FCharacterEvent& Letter)
{
	const TCHAR One = Letter.GetCharacter();
	const bool bFull = MostCharacters > 0 && MyEditableTextBlock->GetText().ToString().Len() >= MostCharacters && !MyEditableTextBlock->AnyTextSelected();
	return bFull && One >= TCHAR(' ') && One != TCHAR(127) ? FReply::Handled() : FReply::Unhandled();
}

void UStudioInput::HandleOnTextChanged(const FText& Now)
{
	PRAGMA_DISABLE_DEPRECATION_WARNINGS
	const FString Before = Text.ToString();
	PRAGMA_ENABLE_DEPRECATION_WARNINGS
	FString Kept = Now.ToString();
	// The game may set more than fits. A person can take away from that, and add nothing.
	const int32 Over = Kept.Len() - FMath::Max(MostCharacters, Before.Len());
	if (MostCharacters <= 0 || Over <= 0)
	{
		Super::HandleOnTextChanged(Now);
		return;
	}
	// Something was pasted: what follows it stays, and its end is left out.
	int32 Behind = 0;
	while (Behind < Before.Len() && Before[Before.Len() - 1 - Behind] == Kept[Kept.Len() - 1 - Behind]) ++Behind;
	Kept.RemoveAt(Kept.Len() - Behind - Over, Over);
	MyEditableTextBlock->SetText(FText::FromString(Kept));
	Super::HandleOnTextChanged(FText::FromString(Kept));
}

FMargin UStudioInput::Inset() const
{
	// Slate leaves room for the cursor on both sides of the text, as wide as FTextEditHelper makes it.
	const float Caret = FMath::Clamp(0.08f * FSlateApplication::Get().GetRenderer()->GetFontMeasureService()->GetMaxCharacterHeight(WidgetStyle.TextStyle.Font), 1.f, 2.f);
	return WidgetStyle.Padding - FMargin(Caret, 0);
}

void UStudioInput::AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector)
{
	CastChecked<UStudioInput>(InThis)->Look.AddReferencedObjects(Collector);
	Super::AddReferencedObjects(InThis, Collector);
}

void UStudioInput::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	if (!MyEditableTextBlock) return;
	StaticCastSharedRef<SStudioInput>(MyEditableTextBlock.ToSharedRef())->SetHintOpacity(bOverride_HintColor ? HintColor.A : 1);
	FStudioFace Rest = FaceOf(Edge, Shadow);
	Rest.Ink = WidgetStyle.ForegroundColor.GetSpecifiedColor();
	const FSlateBrush& Normal = WidgetStyle.BackgroundImageNormal;
	Look.Start(*this, States, Normal, Rest, {{EStudioState::Hover, &WidgetStyle.BackgroundImageHovered, &Normal}, {EStudioState::Focused, &WidgetStyle.BackgroundImageFocused, &Normal}});
	Step();
}

void UStudioInput::Step()
{
	if (!MyEditableTextBlock) return;
	const bool bChanged = Look.Step(StaticCastSharedPtr<SStudioInput>(MyEditableTextBlock)->States(false, false, true));
	// The hint has the color of the text, so while it shows, the text has the color of the hint.
	const FSlateColor Ink = bOverride_HintColor && MyEditableTextBlock->GetText().IsEmpty() ? HintColor.CopyWithNewOpacity(1) : Look.Shown.Ink;
	MyEditableTextBlock->SetTextBoxForegroundColor(Ink);
	MyEditableTextBlock->SetFocusedForegroundColor(Ink);
	if (bChanged) MyEditableTextBlock->Invalidate(EInvalidateWidgetReason::Paint);
}

// ------------------------------------------------------------------------------------------------------------ slider
namespace
{
	class SStudioSlider : public TStudioControl<SSlider>
	{
	public:
		TWeakObjectPtr<UStudioSlider> Owner;

		virtual FVector2D ComputeDesiredSize(float) const override { return Limits->Of(FVector2D::ZeroVector); }

		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& Geometry, const FSlateRect& Culling, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& InStyle, bool bParentEnabled) const override
		{
			bAround = bParentEnabled;
			const UStudioSlider* Slider = Owner.Get();
			if (!Slider) return Layer;
			const FLinearColor Tint = InStyle.GetColorAndOpacityTint();
			const float Long = Slider->Rail.Length(FVector2f(Geometry.GetLocalSize())), Grip = Along(), Place = (Long - Grip) * FMath::Clamp(GetNormalizedValue(), 0.f, 1.f);
			Layer = Painter.Paint(Out, Layer, Geometry, Look->Shown, Tint);
			Layer = Painter.Box(Out, Layer, Slider->Rail.Piece(Geometry, 0, Long), Style->NormalBarImage, Tint * Slider->GetSliderBarColor());
			if (Place > 0) Layer = Painter.Box(Out, Layer, Slider->Rail.Piece(Geometry, 0, Place + Grip / 2), Slider->Bar, Tint);
			const FGeometry Thumb = Slider->Rail.Piece(Geometry, Place, Grip, Slider->Rail.IsUpright() ? Style->NormalThumbImage.ImageSize.X : Style->NormalThumbImage.ImageSize.Y);
			Layer = Painter.Shadow(Out, Layer, Thumb, Slider->ThumbShadow, Tint);
			return Painter.Box(Out, Layer, Thumb, Style->NormalThumbImage, Tint * Slider->GetSliderHandleColor());
		}

		virtual FReply OnMouseButtonDown(const FGeometry& Geometry, const FPointerEvent& Event) override { return At(Geometry, Event, [&] { return SSlider::OnMouseButtonDown(Geometry, Event); }); }
		virtual FReply OnMouseMove(const FGeometry& Geometry, const FPointerEvent& Event) override { return At(Geometry, Event, [&] { return SSlider::OnMouseMove(Geometry, Event); }); }
		virtual FReply OnTouchMoved(const FGeometry& Geometry, const FPointerEvent& Event) override { return At(Geometry, Event, [&] { return SSlider::OnTouchMoved(Geometry, Event); }); }
		virtual FReply OnTouchEnded(const FGeometry& Geometry, const FPointerEvent& Event) override { return At(Geometry, Event, [&] { return SSlider::OnTouchEnded(Geometry, Event); }); }

		virtual FNavigationReply OnNavigation(const FGeometry& Geometry, const FNavigationEvent& Event) override
		{
			const UStudioSlider* Slider = Owner.Get();
			const EUINavigation Way = Event.GetNavigationType();
			if (!Slider || !IsInteractable()) return SLeafWidget::OnNavigation(Geometry, Event);
			const bool bUpright = Slider->Rail.IsUpright();
			const bool bAlong = bUpright ? Way == EUINavigation::Up || Way == EUINavigation::Down : Way == EUINavigation::Left || Way == EUINavigation::Right;
			if (!bAlong) return SLeafWidget::OnNavigation(Geometry, Event);
			const EUINavigation Ways[] = {EUINavigation::Right, EUINavigation::Left, EUINavigation::Up, EUINavigation::Down};
			const bool bMore = Way == Ways[int32(Slider->Rail.Toward)];
			const float Step = GetStepSize() > 0 ? GetStepSize() : (MaxValue - MinValue) / 20;
			CommitValue(FMath::Clamp(GetValue() + (bMore ? Step : -Step), MinValue, MaxValue));
			return FNavigationReply::Stop();
		}

	protected:
		/** The base class works out the value for a slider without padding that only grows to the right or up. */
		virtual void CommitValue(float Value) override { SSlider::CommitValue(Pointed.Get(Value)); }

	private:
		float Along() const { return Owner->Rail.IsUpright() ? Style->NormalThumbImage.ImageSize.Y : Style->NormalThumbImage.ImageSize.X; }

		FReply At(const FGeometry& Geometry, const FPointerEvent& Event, TFunctionRef<FReply()> Handle)
		{
			if (Owner.IsValid())
			{
				const FStudioRail& Rail = Owner->Rail;
				const float Way = Rail.Length(FVector2f(Geometry.GetLocalSize())) - Along();
				const float Part = Way > 0 ? FMath::Clamp((Rail.Along(Geometry, FVector2f(Geometry.AbsoluteToLocal(Event.GetScreenSpacePosition()))) - Along() / 2) / Way, 0.f, 1.f) : 0.f;
				const float Step = GetStepSize(), Range = MaxValue - MinValue;
				Pointed = Step > 0 ? FMath::Clamp(MinValue + FMath::RoundToFloat(Part * Range / Step) * Step, MinValue, MaxValue) : MinValue + Part * Range;
			}
			FReply Reply = Handle();
			Pointed.Reset();
			return Reply;
		}

		TOptional<float> Pointed;
	};
}

UStudioSlider::UStudioSlider()
{
	Bar = Background = Edge = Nothing();
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	RequiresControllerLock = false;
	StepSize = 0;
PRAGMA_ENABLE_DEPRECATION_WARNINGS
}

TSharedRef<SWidget> UStudioSlider::RebuildWidget()
{
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	const TSharedRef<SStudioSlider> Made = SNew(SStudioSlider)
		.Style(&WidgetStyle)
		.IsFocusable(IsFocusable)
		.OnMouseCaptureBegin(BIND_UOBJECT_DELEGATE(FSimpleDelegate, HandleOnMouseCaptureBegin))
		.OnMouseCaptureEnd(BIND_UOBJECT_DELEGATE(FSimpleDelegate, HandleOnMouseCaptureEnd))
		.OnControllerCaptureBegin(BIND_UOBJECT_DELEGATE(FSimpleDelegate, HandleOnControllerCaptureBegin))
		.OnControllerCaptureEnd(BIND_UOBJECT_DELEGATE(FSimpleDelegate, HandleOnControllerCaptureEnd))
		.OnValueChanged(BIND_UOBJECT_DELEGATE(FOnFloatValueChanged, HandleOnValueChanged));
PRAGMA_ENABLE_DEPRECATION_WARNINGS
	Made->Owner = this;
	Made->Begin(Look, Size, [This = TWeakObjectPtr<UStudioSlider>(this)] { if (This.IsValid()) This->Step(); });
	MySlider = Made;
	return Made;
}

void UStudioSlider::AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector)
{
	CastChecked<UStudioSlider>(InThis)->Look.AddReferencedObjects(Collector);
	Super::AddReferencedObjects(InThis, Collector);
}

void UStudioSlider::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	if (!MySlider) return;
	MySlider->SetOrientation(Rail.IsUpright() ? Orient_Vertical : Orient_Horizontal);
	Look.Start(*this, States, Background, FaceOf(Edge, Shadow), {});
	Step();
}

void UStudioSlider::Step()
{
	if (MySlider && Look.Step(StaticCastSharedPtr<SStudioSlider>(MySlider)->States(MySlider->HasMouseCapture(), false))) MySlider->Invalidate(EInvalidateWidgetReason::Paint);
}

// ------------------------------------------------------------------------------------------------------------ progress
namespace
{
	class SStudioProgress : public SProgressBar
	{
	public:
		TWeakObjectPtr<const UStudioProgress> Owner;

		virtual FVector2D ComputeDesiredSize(float) const override { return Owner.IsValid() ? Owner->Size.Of(FVector2D::ZeroVector) : FVector2D::ZeroVector; }

		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& Geometry, const FSlateRect& Culling, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& InStyle, bool bParentEnabled) const override
		{
			const UStudioProgress* Progress = Owner.Get();
			if (!Progress) return Layer;
			const FLinearColor Tint = InStyle.GetColorAndOpacityTint();
			const float Long = Progress->Rail.Length(FVector2f(Geometry.GetLocalSize())), Part = FMath::Clamp(Progress->GetPercent(), 0.f, 1.f);
			FStudioFace Face = FaceOf(Progress->Edge, Progress->Shadow);
			Face.Fill = Progress->Background;
			Layer = Painter.Paint(Out, Layer, Geometry, Face, Tint);
			Layer = Painter.Box(Out, Layer, Progress->Rail.Piece(Geometry, 0, Long), Progress->GetWidgetStyle().BackgroundImage, Tint);
			return Painter.Box(Out, Layer, Progress->Rail.Piece(Geometry, 0, Long * Part), Progress->GetWidgetStyle().FillImage, Tint * Progress->GetFillColorAndOpacity());
		}

	private:
		FStudioPainter Painter;
	};
}

UStudioProgress::UStudioProgress()
{
	Background = Edge = Nothing();
}

TSharedRef<SWidget> UStudioProgress::RebuildWidget()
{
	const TSharedRef<SStudioProgress> Made = SNew(SStudioProgress);
	Made->Owner = this;
	MyProgressBar = Made;
	return Made;
}

void UStudioProgress::SynchronizeProperties()
{
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	Percent = MaxValue > MinValue ? FMath::Clamp((Value - MinValue) / (MaxValue - MinValue), 0.f, 1.f) : 0;
PRAGMA_ENABLE_DEPRECATION_WARNINGS
	Super::SynchronizeProperties();
}

void UStudioProgress::SetValue(float NewValue)
{
	if (Value == NewValue) return;
	Value = NewValue;
	SetPercent(MaxValue > MinValue ? FMath::Clamp((Value - MinValue) / (MaxValue - MinValue), 0.f, 1.f) : 0);
	OnValueChanged.Broadcast(Value);
}
