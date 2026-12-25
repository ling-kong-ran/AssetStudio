#include "StudioImage.h"

#include "Rendering/DrawElements.h"
#include "Widgets/Images/SImage.h"

namespace
{
	class SStudioImage : public SImage
	{
	public:
		TWeakObjectPtr<const UStudioImage> Owner;

		virtual void Tick(const FGeometry& Geometry, const double Time, const float Delta) override
		{
			SImage::Tick(Geometry, Time, Delta);
			const FVector2f Now = FVector2f(Geometry.GetLocalSize());
			if (Now.Equals(Last, 0.01f)) return;
			Last = Now;
			Invalidate(EInvalidateWidgetReason::Layout);
		}

		virtual FVector2D ComputeDesiredSize(float) const override
		{
			const UStudioImage* Image = Owner.Get();
			if (!Image) return FVector2D::ZeroVector;
			const FVector2f Own = Image->GetBrush().ImageSize;
			FVector2D Out = FVector2D::ZeroVector;
			if (Image->Follow == EStudioFollow::Width && Own.Y > 0) Out.X = Last.Y * Own.X / Own.Y;
			if (Image->Follow == EStudioFollow::Height && Own.X > 0) Out.Y = Last.X * Own.Y / Own.X;
			return Image->Size.Of(Out);
		}

		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& Geometry, const FSlateRect& Culling, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& Style, bool bParentEnabled) const override
		{
			const UStudioImage* Image = Owner.Get();
			if (!Image || Image->GetBrush().DrawAs == ESlateBrushDrawType::NoDrawType) return Layer;
			FSlateBrush Brush = Image->GetBrush();
			const FVector2f Place = FVector2f(Geometry.GetLocalSize()), Own = Brush.ImageSize;
			if (Place.X <= 0 || Place.Y <= 0) return Layer;
			FVector2f Scale = Own.X > 0 && Own.Y > 0 ? Place / Own : FVector2f::UnitVector;
			if (Image->Fit == EStudioFit::Contain) Scale = FVector2f(Scale.GetMin());
			if (Image->Fit == EStudioFit::Cover)
			{
				const FVector2f Seen = Scale / Scale.GetMax();  // the part of the picture that is left
				Brush.SetUVRegion(FBox2f((FVector2f::UnitVector - Seen) / 2, (FVector2f::UnitVector + Seen) / 2));
			}
			const FVector2f Shown = Image->Fit == EStudioFit::Contain ? Own * Scale : Place;
			const FMargin& Reach = Image->Reach;
			const FVector2f From = (Place - Shown) / 2 - FVector2f(Reach.Left, Reach.Top) * Scale;
			const FVector2f Whole = Shown + FVector2f(Reach.Left + Reach.Right, Reach.Top + Reach.Bottom) * Scale;
			FSlateDrawElement::MakeBox(Out, Layer, Geometry.ToPaintGeometry(Whole, FSlateLayoutTransform(From)), &Brush, ESlateDrawEffect::None,
				Style.GetColorAndOpacityTint() * Image->GetColorAndOpacity() * Brush.GetTint(Style));
			return Layer;
		}

	private:
		FVector2f Last = FVector2f::ZeroVector;
	};
}

TSharedRef<SWidget> UStudioImage::RebuildWidget()
{
	const TSharedRef<SStudioImage> Made = SNew(SStudioImage);
	Made->Owner = this;
	Made->SetCanTick(Follow != EStudioFollow::Nothing);
	MyImage = Made;
	return Made;
}
