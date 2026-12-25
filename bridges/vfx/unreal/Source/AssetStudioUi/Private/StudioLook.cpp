#include "StudioLook.h"

#include "Components/Image.h"
#include "Components/TextBlock.h"
#include "Rendering/DrawElements.h"
#include "StudioBox.h"
#include "StudioGradient.h"
#include "StudioImage.h"
#include "StudioWidget.h"
#include "Widgets/SWidget.h"

DEFINE_LOG_CATEGORY_STATIC(LogStudioUi, Log, All);

namespace
{
	namespace EField { enum : uint8 { Fill = 1, Line = 2, Edge = 4, Shadow = 8, Ink = 16, Opacity = 32, Moved = 64 }; }

	constexpr EStudioState Later[] = {EStudioState::Selected, EStudioState::Hover, EStudioState::Focused, EStudioState::Pressed, EStudioState::Disabled};

	uint8 FieldsOf(const FStudioChange& Row)
	{
		return (Row.bOverride_Fill ? EField::Fill : 0) | (Row.bOverride_Line ? EField::Line : 0) | (Row.bOverride_Edge ? EField::Edge : 0) | (Row.bOverride_Shadow ? EField::Shadow : 0) | (Row.bOverride_Ink ? EField::Ink : 0) | (Row.bOverride_Opacity ? EField::Opacity : 0)
			| (Row.bOverride_Scale || Row.bOverride_Move ? EField::Moved : 0);
	}

	void TakeFill(FSlateBrush& Into, const FSlateBrush& From)
	{
		const FSlateBrushOutlineSettings Outline = Into.OutlineSettings;
		Into = From;
		Into.OutlineSettings = Outline;
	}

	void TakeLine(FSlateBrush& Into, const FSlateBrush& From)
	{
		Into.OutlineSettings.Color = From.OutlineSettings.Color;
		Into.OutlineSettings.Width = From.OutlineSettings.Width;
	}

	bool SameFill(const FSlateBrush& A, const FSlateBrush& B)
	{
		return A.DrawAs == B.DrawAs && A.TintColor == B.TintColor && A.GetResourceObject() == B.GetResourceObject() && A.Margin == B.Margin;
	}

	bool SameLine(const FSlateBrush& A, const FSlateBrush& B)
	{
		return A.OutlineSettings.Color == B.OutlineSettings.Color && A.OutlineSettings.Width == B.OutlineSettings.Width;
	}

	/** Mixed so that a color that is not there adds nothing of its own. */
	FLinearColor Mixed(const FLinearColor& A, const FLinearColor& B, float T)
	{
		const float Alpha = FMath::Lerp(A.A, B.A, T);
		if (Alpha <= 0) return FLinearColor(B.R, B.G, B.B, 0);
		const auto Part = [&](float X, float Y) { return FMath::Lerp(X * A.A, Y * B.A, T) / Alpha; };
		return FLinearColor(Part(A.R, B.R), Part(A.G, B.G), Part(A.B, B.B), Alpha);
	}

	FSlateColor Mixed(const FSlateColor& A, const FSlateColor& B, float T)
	{
		return FSlateColor(Mixed(A.GetSpecifiedColor(), B.GetSpecifiedColor(), T));
	}

	/** One picture does not turn into another one; colors do. */
	FSlateBrush Mixed(const FSlateBrush& A, const FSlateBrush& B, float T)
	{
		FSlateBrush Out = B;
		if (A.DrawAs == B.DrawAs)
		{
			if (A.GetResourceObject() == B.GetResourceObject()) Out.TintColor = Mixed(A.TintColor, B.TintColor, T);
			Out.OutlineSettings.Color = Mixed(A.OutlineSettings.Color, B.OutlineSettings.Color, T);
			Out.OutlineSettings.Width = FMath::Lerp(A.OutlineSettings.Width, B.OutlineSettings.Width, T);
		}
		return Out;
	}

	FStudioFace Mixed(const FStudioFace& A, const FStudioFace& B, float T)
	{
		FStudioFace Out;
		Out.Fill = Mixed(A.Fill, B.Fill, T);
		Out.Edge = Mixed(A.Edge, B.Edge, T);
		Out.Shadow.Image = Mixed(A.Shadow.Image, B.Shadow.Image, T);
		Out.Shadow.Reach = B.Shadow.Reach;
		Out.Ink = Mixed(A.Ink, B.Ink, T);
		Out.Opacity = FMath::Lerp(A.Opacity, B.Opacity, T);
		Out.Scale = FMath::Lerp(A.Scale, B.Scale, T);
		Out.Move = FMath::Lerp(A.Move, B.Move, double(T));
		return Out;
	}

	float Eased(EStudioEase Ease, float T)
	{
		switch (Ease)
		{
		case EStudioEase::In: return FMath::InterpEaseIn(0.f, 1.f, T, 3.f);
		case EStudioEase::Out: return FMath::InterpEaseOut(0.f, 1.f, T, 3.f);
		case EStudioEase::Smooth: return FMath::InterpEaseInOut(0.f, 1.f, T, 3.f);
		default: return T;
		}
	}

	/** Widgets that show a box or picture, a text or an ink. */
	void Read(const UWidget& Widget, FStudioFace& Face)
	{
		Face.Opacity = Widget.GetRenderOpacity();
		if (const UStudioBox* Box = Cast<UStudioBox>(&Widget)) { Face.Fill = Box->GetFill(); Face.Edge = Box->Edge; Face.Shadow = Box->Shadow; }
		else if (const UImage* Image = Cast<UImage>(&Widget)) { Face.Fill = Image->GetBrush(); Face.Ink = Image->GetColorAndOpacity(); }
		else if (const UTextBlock* Text = Cast<UTextBlock>(&Widget)) Face.Ink = Text->GetColorAndOpacity().GetSpecifiedColor();
	}
}

FVector2D FStudioSize::Of(FVector2D Content) const
{
	const auto Side = [](double Value, double Low, double High) { return FMath::Max(High > 0 ? FMath::Min(Value, High) : Value, Low); };
	return FVector2D(Side(Content.X, Least.X, Most.X), Side(Content.Y, Least.Y, Most.Y));
}

FStudioFace::FStudioFace()
{
	Fill.DrawAs = ESlateBrushDrawType::NoDrawType;
	Edge.DrawAs = ESlateBrushDrawType::NoDrawType;
}

uint8 FStudioLook::StatesOf(const SWidget& Widget, bool bAround, bool bPressed, bool bSelected, bool bAlways)
{
	uint8 Now = bSelected ? Bit(EStudioState::Selected) : 0;
	if (!bAround || !Widget.IsEnabled()) return Now | Bit(EStudioState::Disabled);
	if (Widget.IsHovered()) Now |= Bit(EStudioState::Hover);
	if (bPressed) Now |= Bit(EStudioState::Pressed);
	const TOptional<EFocusCause> Cause = Widget.HasAnyUserFocus();
	if (bAlways ? Widget.HasAnyUserFocusOrFocusedDescendants() : Cause.IsSet() && Cause.GetValue() != EFocusCause::Mouse) Now |= Bit(EStudioState::Focused);
	return Now;
}

bool FStudioLook::HasLookFor(EStudioState State) const
{
	return States.Changes.ContainsByPredicate([State](const FStudioChange& Row) { return Row.State == State; })
		|| Slots.ContainsByPredicate([State](const FStudioSlot& Slot) { return Slot.State == State && !(SameFill(*Slot.Look, *Slot.Rest) && SameLine(*Slot.Look, *Slot.Rest)); });
}

void FStudioLook::AddReferencedObjects(FReferenceCollector& Collector)
{
	for (FPart& Part : Parts)
	{
		for (FStudioFace* Face : {&Part.Rest, &Part.From, &Part.To, &Part.Now})
		{
			for (FSlateBrush* Brush : {&Face->Fill, &Face->Edge, &Face->Shadow.Image}) Brush->AddReferencedObjects(Collector);
		}
	}
	for (FSlateBrush* Brush : {&Shown.Fill, &Shown.Edge, &Shown.Shadow.Image}) Brush->AddReferencedObjects(Collector);
	for (FSlateBrush& Brush : Seen) Brush.AddReferencedObjects(Collector);
}

void FStudioLook::Start(UWidget& InControl, const FStudioStates& InStates, const FSlateBrush& InFill, const FStudioFace& Rest, TArray<FStudioSlot> InSlots)
{
	for (FPart& Part : Parts)  // what is shown now is no rest
	{
		Notice(Part);
		Part.Now = Part.Rest;
		Put(Part);
	}
	Parts.Reset();
	Control = &InControl;
	States = InStates;
	Fill = &InFill;
	Slots = MoveTemp(InSlots);
	Seen.Reset();
	for (const FStudioSlot& Slot : Slots) Seen.Add(*Slot.Look);
	bFresh = true;

	TArray<FString> Paths = {FString()};
	for (const FStudioChange& Row : States.Changes) Paths.AddUnique(Row.Widget);
	const UUserWidget* Owner = InControl.GetTypedOuter<UUserWidget>();
	for (const FString& Path : Paths)
	{
		UWidget* Widget = Path.IsEmpty() ? &InControl : Owner ? UStudioWidget::Find(*Owner, Path) : nullptr;
		if (!Widget)
		{
			UE_LOG(LogStudioUi, Warning, TEXT("%s: its states change the widget %s, which is not there."), *InControl.GetName(), *Path);
			continue;
		}
		FPart& Part = Parts.AddDefaulted_GetRef();
		Part.Widget = Widget;
		Part.Path = Path;
		Part.Rest = Path.IsEmpty() ? Rest : FStudioFace();
		if (Path.IsEmpty()) { Part.Rest.Fill = InFill; Part.Rest.Opacity = Widget->GetRenderOpacity(); }
		else Read(*Widget, Part.Rest);
		const FWidgetTransform& Transform = Widget->GetRenderTransform();
		Part.Scale = Transform.Scale;
		Part.Place = Transform.Translation;
		for (const FStudioChange& Row : States.Changes) if (Row.Widget == Path) Part.Fields |= FieldsOf(Row);
		Part.Now = Part.To = Part.Rest;
	}
	Shown = Parts[0].Now;
}

void FStudioLook::Change(FStudioFace& Face, const FStudioChange& Row) const
{
	if (Row.bOverride_Fill) TakeFill(Face.Fill, Row.Fill);
	if (Row.bOverride_Line) { Face.Fill.OutlineSettings.Color = Row.LineColor; Face.Fill.OutlineSettings.Width = Row.LineWidth; }
	if (Row.bOverride_Edge) Face.Edge = Row.Edge;
	if (Row.bOverride_Shadow) Face.Shadow = Row.Shadow;
	if (Row.bOverride_Ink) Face.Ink = Row.Ink;
	if (Row.bOverride_Opacity) Face.Opacity = Row.Opacity;
	if (Row.bOverride_Scale) Face.Scale = Row.Scale;
	if (Row.bOverride_Move) Face.Move = Row.Move;
}

void FStudioLook::ChangeOwn(FStudioFace& Face, uint8 Now) const
{
	const bool bSelected = Now & Bit(EStudioState::Selected);
	for (const EStudioState State : Later)
	{
		if (!(Now & Bit(State))) continue;
		for (const FStudioSlot& Slot : Slots)
		{
			if (Slot.State != State || Slot.Selected.Get(bSelected) != bSelected) continue;
			if (!SameFill(*Slot.Look, *Slot.Rest)) TakeFill(Face.Fill, *Slot.Look);
			if (!SameLine(*Slot.Look, *Slot.Rest)) TakeLine(Face.Fill, *Slot.Look);
		}
		for (const FStudioChange& Row : States.Changes) if (Row.State == State && Row.Widget.IsEmpty()) Change(Face, Row);
	}
}

void FStudioLook::Put(const FPart& Part) const
{
	UWidget* Widget = Part.Widget.Get();
	if (!Widget) return;
	if (Part.Fields & EField::Opacity) Widget->SetRenderOpacity(Part.Now.Opacity);
	if (Part.Fields & EField::Moved)
	{
		FWidgetTransform Transform = Widget->GetRenderTransform();
		Transform.Scale = Part.Scale * Part.Now.Scale;
		Transform.Translation = Part.Place + Part.Now.Move;
		Widget->SetRenderTransform(Transform);
	}
	if (UStudioBox* Box = Cast<UStudioBox>(Widget))
	{
		if (Part.Fields & (EField::Fill | EField::Line)) Box->SetBrush(Part.Now.Fill);
		if (Part.Fields & EField::Edge) Box->SetEdge(Part.Now.Edge);
		if (Part.Fields & EField::Shadow) Box->SetShadow(Part.Now.Shadow);
	}
	else if (UImage* Image = Cast<UImage>(Widget))
	{
		if (Part.Fields & EField::Fill) Image->SetBrush(Part.Now.Fill);
		if (Part.Fields & EField::Ink) Image->SetColorAndOpacity(Part.Now.Ink);
	}
	else if (UTextBlock* Text = Cast<UTextBlock>(Widget))
	{
		if (Part.Fields & EField::Ink) Text->SetColorAndOpacity(Part.Now.Ink);
	}
}

/** What a widget has now and was not put there. */
void FStudioLook::Notice(FPart& Part)
{
	const UWidget* Widget = Part.Widget.Get();
	if (!Widget) return;
	FStudioFace Here;
	Read(*Widget, Here);
	if ((Part.Fields & EField::Opacity) && Here.Opacity != Part.Now.Opacity) Part.Rest.Opacity = Part.Now.Opacity = Here.Opacity;
	if (Part.Fields & EField::Moved)
	{
		const FWidgetTransform& Transform = Widget->GetRenderTransform();
		if (Transform.Scale != Part.Scale * Part.Now.Scale) Part.Scale = Part.Now.Scale > 0 ? Transform.Scale / Part.Now.Scale : Transform.Scale;
		if (Transform.Translation != Part.Place + Part.Now.Move) Part.Place = Transform.Translation - Part.Now.Move;
	}
	if (Part.Path.IsEmpty()) return;  // the rest is in its style
	if ((Part.Fields & (EField::Fill | EField::Line)) && !(Here.Fill == Part.Now.Fill)) Part.Rest.Fill = Part.Now.Fill = Here.Fill;
	if ((Part.Fields & EField::Edge) && !(Here.Edge == Part.Now.Edge)) Part.Rest.Edge = Part.Now.Edge = Here.Edge;
	if ((Part.Fields & EField::Shadow) && !(Here.Shadow.Image == Part.Now.Shadow.Image && Here.Shadow.Reach == Part.Now.Shadow.Reach)) Part.Rest.Shadow = Part.Now.Shadow = Here.Shadow;
	if ((Part.Fields & EField::Ink) && Here.Ink != Part.Now.Ink) Part.Rest.Ink = Part.Now.Ink = Here.Ink;
}

bool FStudioLook::Step(uint8 Now)
{
	if (Parts.IsEmpty()) return false;
	bool bStyle = !(Parts[0].Rest.Fill == *Fill);
	if (bStyle) Parts[0].Rest.Fill = *Fill;
	for (int32 I = 0; I < Slots.Num(); ++I)
	{
		if (!(Seen[I] == *Slots[I].Look)) { Seen[I] = *Slots[I].Look; bStyle = true; }
	}
	const double Time = FPlatformTime::Seconds();
	const bool bOther = bFresh || bStyle || Now != Last;
	if (bOther || bMoving) for (FPart& Part : Parts) Notice(Part);
	if (bOther)
	{
		for (int32 I = 0; I < Parts.Num(); ++I)
		{
			FPart& Part = Parts[I];
			Part.From = Part.Now;
			Part.To = Part.Rest;
			if (I == 0) ChangeOwn(Part.To, Now);
			else for (const FStudioChange& Row : States.Changes) if (Row.Widget == Part.Path && (Now & Bit(Row.State))) Change(Part.To, Row);
		}
		Last = Now;
		Began = Time;
		bMoving = true;
	}
	if (!bMoving) return false;
	const float T = bFresh || States.Seconds <= 0 ? 1.f : FMath::Min(1.f, float((Time - Began) / States.Seconds));
	for (FPart& Part : Parts)
	{
		Part.Now = T < 1 ? Mixed(Part.From, Part.To, Eased(States.Ease, T)) : Part.To;
		Put(Part);
	}
	Shown = Parts[0].Now;
	bMoving = T < 1;
	bFresh = false;
	return true;
}

// ------------------------------------------------------------------------------------------------------------ paint
namespace
{
	/** Corners as round as they fit into a box. Top left, top right, bottom right, bottom left. */
	FVector4f Fitting(FVector4f R, FVector2f Size)
	{
		const float Most = FMath::Max(FMath::Max(R.X + R.Y, R.W + R.Z) / Size.X, FMath::Max(R.X + R.W, R.Y + R.Z) / Size.Y);
		return Most > 1 ? R / Most : R;
	}
}

int32 FStudioPainter::Clip(FSlateWindowElementList& Out, const FGeometry& Geometry, FVector4f Radii)
{
	const FVector2f Size = FVector2f(Geometry.GetLocalSize());
	if (Size.X <= 0 || Size.Y <= 0) return 0;
	Out.PushClip(FSlateClippingZone(Geometry));
	const FVector4f R = Fitting(Radii, Size);
	const float Largest = FMath::Max(FMath::Max(R.X, R.Y), FMath::Max(R.Z, R.W)) * Geometry.GetAccumulatedLayoutTransform().GetScale();
	if (Largest <= 0) return 1;
	// Slate clips with four-sided shapes. One that is turned touches all four corners, and enough of them together are round to
	// a tenth of a pixel.
	const int32 Turns = FMath::Clamp(FMath::CeilToInt(UE_HALF_PI / (2 * FMath::Acos(1 - FMath::Min(0.1f / Largest, 1.f)))) - 1, 1, 24);
	const FSlateRenderTransform& Place = Geometry.GetAccumulatedRenderTransform();
	const FVector2f Middles[] = {{Size.X - R.Z, Size.Y - R.Z}, {R.W, Size.Y - R.W}, {R.X, R.X}, {Size.X - R.Y, R.Y}};  // from bottom right, clockwise
	const float Rounds[] = {R.Z, R.W, R.X, R.Y};
	for (int32 I = 1; I <= Turns; ++I)
	{
		float Sine, Cosine;
		FMath::SinCos(&Sine, &Cosine, UE_HALF_PI * I / (Turns + 1));
		const FVector2f Ways[] = {{Cosine, Sine}, {-Sine, Cosine}, {-Cosine, -Sine}, {Sine, -Cosine}};
		FVector2f Points[4];
		for (int32 Side = 0; Side < 4; ++Side)
		{
			const int32 After = (Side + 1) % 4;
			const auto Off = [&](int32 One) { return FVector2f::DotProduct(Middles[One], Ways[One]) + Rounds[One]; };
			Points[Side] = Place.TransformPoint(Ways[Side] * Off(Side) + Ways[After] * Off(After));
		}
		Out.PushClip(FSlateClippingZone(Points[2], Points[3], Points[1], Points[0]));
	}
	return Turns + 1;
}

int32 FStudioPainter::Paint(FSlateWindowElementList& Out, int32 Layer, const FGeometry& Geometry, const FStudioFace& Face, const FLinearColor& Tint) const
{
	Layer = Shadow(Out, Layer, Geometry, Face.Shadow, Tint);
	Layer = Box(Out, Layer, Geometry, Face.Fill, Tint);
	return Box(Out, Layer, Geometry, Face.Edge, Tint);
}

int32 FStudioPainter::Shadow(FSlateWindowElementList& Out, int32 Layer, const FGeometry& Geometry, const FStudioShadow& Soft, const FLinearColor& Tint) const
{
	const FVector2f Size = FVector2f(Geometry.GetLocalSize()) + FVector2f(Soft.Reach.Left + Soft.Reach.Right, Soft.Reach.Top + Soft.Reach.Bottom);
	return Box(Out, Layer, Geometry.MakeChild(Size, FSlateLayoutTransform(FVector2f(-Soft.Reach.Left, -Soft.Reach.Top))), Soft.Image, Tint);
}

int32 FStudioPainter::Box(FSlateWindowElementList& Out, int32 Layer, const FGeometry& Geometry, const FSlateBrush& Brush, const FLinearColor& Tint) const
{
	const FVector2f Size = FVector2f(Geometry.GetLocalSize());
	if (Brush.DrawAs == ESlateBrushDrawType::NoDrawType || Size.X <= 0 || Size.Y <= 0) return Layer;
	FSlateBrush Shown = Brush;
	FLinearColor Fill = Brush.TintColor.GetSpecifiedColor();
	if (const UStudioGradient* Gradient = Cast<UStudioGradient>(Brush.GetResourceObject()))
	{
		Shown.SetUVRegion(Gradient->Region(Size));
		Fill *= Gradient->Middle();
	}
	// Slate takes the margins of a picture in its pixels, whatever size the brush gives it. One with more pixels than that, for
	// large screens, is drawn on a place that is larger by as much, and scaled down.
	const UTexture* Picture = Shown.DrawAs == ESlateBrushDrawType::Box ? Cast<UTexture>(Shown.GetResourceObject()) : nullptr;
	const float Finer = Picture && Picture->GetSurfaceWidth() > 0 && Shown.ImageSize.X > 0 ? Picture->GetSurfaceWidth() / Shown.ImageSize.X : 1;
	const auto Draw = [&](const FSlateBrush& One)
	{
		FSlateDrawElement::MakeBox(Out, Layer++, Geometry.ToPaintGeometry(Size * Finer, FSlateLayoutTransform(1 / Finer)), &One, ESlateDrawEffect::None, One.TintColor.GetSpecifiedColor() * Tint);
	};
	if (Shown.DrawAs != ESlateBrushDrawType::RoundedBox)
	{
		Draw(Shown);
		return Layer;
	}
	FSlateBrushOutlineSettings& Outline = Shown.OutlineSettings;
	Outline.CornerRadii = FVector4(Fitting(FVector4f(Outline.CornerRadii), Size));
	const FLinearColor Line = Outline.Color.GetSpecifiedColor() * Tint;
	Outline.Color = Line;
	Outline.bUseBrushTransparency = false;
	// Slate blends fill and line where they meet, also when one of them is not there. That one takes the color of the other, or
	// the edge would turn dark.
	const auto Without = [](const FLinearColor& Color) { return Color.CopyWithNewOpacity(0); };
	if (Outline.Width <= 0) Outline.Color = Without(Fill * Tint);
	else if (Shown.TintColor.GetSpecifiedColor().A <= 0) Shown.TintColor = Without(Outline.Color.GetSpecifiedColor());
	// The line takes the place of the fill, so one that lets the fill through has to lie on top of it.
	if (Outline.Width > 0 && Line.A < 1)
	{
		FSlateBrush Above = Shown;
		Above.SetResourceObject(nullptr);
		Above.TintColor = Without(Line);
		Outline.Width = 0;
		Outline.Color = Without(Fill * Tint);
		Draw(Shown);
		Draw(Above);
	}
	else Draw(Shown);
	return Layer;
}
