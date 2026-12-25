#include "StudioBox.h"

#include "Components/BorderSlot.h"
#include "HAL/IConsoleManager.h"
#include "Widgets/Layout/SBackgroundBlur.h"
#include "Widgets/Layout/SBorder.h"

namespace
{
	class SStudioBox : public SBorder
	{
	public:
		TWeakObjectPtr<const UStudioBox> Owner;

		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& Geometry, const FSlateRect& Culling, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& Style, bool bParentEnabled) const override
		{
			const UStudioBox* Box = Owner.Get();
			if (!Box) return Layer;
			FStudioFace Face;
			Face.Fill = Box->GetFill();
			Face.Fill.TintColor = Face.Fill.TintColor.GetSpecifiedColor() * Box->GetBrushColor();
			Face.Edge = Box->Edge;
			Face.Shadow = Box->Shadow;
			Layer = Painter.Paint(Out, Layer, Geometry, Face, Style.GetColorAndOpacityTint());
			const int32 Clips = Box->bClipRound ? FStudioPainter::Clip(Out, Geometry, FVector4f(Face.Fill.OutlineSettings.CornerRadii)) : 0;
			Layer = SCompoundWidget::OnPaint(Args, Geometry, Culling, Out, Layer, Style, bParentEnabled);
			for (int32 I = 0; I < Clips; ++I) Out.PopClip();
			return Layer;
		}

		virtual FVector2D ComputeDesiredSize(float Scale) const override
		{
			const FVector2D Content = SBorder::ComputeDesiredSize(Scale);
			return Owner.IsValid() ? Owner->Size.Of(Content) : Content;
		}

	private:
		FStudioPainter Painter;
	};
}

UStudioBox::UStudioBox()
{
	Edge.DrawAs = ESlateBrushDrawType::NoDrawType;
}

TSharedRef<SWidget> UStudioBox::RebuildWidget()
{
	const TSharedRef<SStudioBox> Made = SNew(SStudioBox).FlipForRightToLeftFlowDirection(bFlipForRightToLeftFlowDirection);
	Made->Owner = this;
	MyBorder = Made;
	if (GetChildrenCount() > 0) Cast<UBorderSlot>(GetContentSlot())->BuildSlot(MyBorder.ToSharedRef());
	return Made;
}

const FSlateBrush& UStudioBox::GetFill() const
{
PRAGMA_DISABLE_DEPRECATION_WARNINGS
	return Background;
PRAGMA_ENABLE_DEPRECATION_WARNINGS
}

void UStudioBox::SetShadow(const FStudioShadow& Value)
{
	Shadow = Value;
	if (MyBorder) MyBorder->Invalidate(EInvalidateWidgetReason::Paint);
}

void UStudioBox::SetEdge(const FSlateBrush& Value)
{
	Edge = Value;
	if (MyBorder) MyBorder->Invalidate(EInvalidateWidgetReason::Paint);
}

// ------------------------------------------------------------------------------------------------------------ blur
void UStudioBlur::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	Bind();
}

void UStudioBlur::SetBlurStrength(float Value)
{
	Super::SetBlurStrength(Value);
	Bind();
}

void UStudioBlur::SetCornerRadius(FVector4 Value)
{
	Super::SetCornerRadius(Value);
	Bind();
}

void UStudioBlur::Bind()
{
	if (!MyBackgroundBlur) return;
	MyBackgroundBlur->SetBlurStrength(TAttribute<float>::Create(TAttribute<float>::FGetter::CreateUObject(this, &UStudioBlur::Strength)));
	MyBackgroundBlur->SetCornerRadius(TAttribute<FVector4>::Create(TAttribute<FVector4>::FGetter::CreateUObject(this, &UStudioBlur::Corners)));
}

float UStudioBlur::Strength() const
{
	return GetBlurStrength() * MyBackgroundBlur->GetTickSpaceGeometry().Scale;
}

FVector4 UStudioBlur::Corners() const
{
	// Slate blurs a smaller copy when the blur is wide (SBackgroundBlur::ComputeEffectiveKernelSize), and measures the corners in its pixels.
	static const IConsoleVariable* Smaller = IConsoleManager::Get().FindConsoleVariable(TEXT("Slate.BackgroundBlurDownsample"));
	const int32 Reach = GetOverrideAutoRadiusCalculation() ? GetBlurRadius() : FMath::RoundToInt(Strength() * 3);
	const int32 Times = Reach <= 9 || !Smaller || !Smaller->GetInt() ? 1 : Reach < 64 ? 2 : Reach < 96 ? 3 : 4;
	return GetCornerRadius() / Times;
}
