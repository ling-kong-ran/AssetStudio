#include "StudioText.h"

#include "Fonts/FontMeasure.h"
#include "Framework/Application/SlateApplication.h"
#include "Widgets/Text/STextBlock.h"

namespace
{
	constexpr float Smallest = 0.5f, Less = 0.02f;

	class SStudioText : public STextBlock
	{
	public:
		FStudioSize Limits;
		float LineHeight = 0, Baseline = 0;
		int32 MostLines = 0;
		bool bShrink = false, bWraps = false;

		/** Takes the font as it was drawn. */
		void Restart(const FSlateFontInfo& InFont)
		{
			Drawn = InFont;
			Fitted = FVector2f::ZeroVector;
			bWaits = false;
			SetScale(1);
			SetCanTick(bShrink);
		}

		virtual FVector2D ComputeDesiredSize(float LayoutScale) const override
		{
			SStudioText& Self = const_cast<SStudioText&>(*this);
			Self.Set(LayoutScale);
			FVector2D Size = STextBlock::ComputeDesiredSize(LayoutScale);
			if (MostLines > 0 && LineHeight > 0) Size.Y = FMath::Min(Size.Y, double(MostLines * LineHeight * Scale));
			return Limits.Of(Size);
		}

		virtual void Tick(const FGeometry& Geometry, const double Time, const float Delta) override
		{
			STextBlock::Tick(Geometry, Time, Delta);
			const FVector2f Place = FVector2f(Geometry.GetLocalSize());
			const FString& Now = GetText().ToString();
			const bool bSame = Now == FittedText && !bWaits;
			if (Place.X <= 0 || (bSame && Place.Equals(Fitted, 0.01f))) return;
			const float LayoutScale = Geometry.GetAccumulatedLayoutTransform().GetScale();
			const bool bGrew = Place.X > Fitted.X + 0.01f || Place.Y > Fitted.Y + 0.01f, bOtherWidth = !FMath::IsNearlyEqual(Place.X, Fitted.X, 0.01f);
			Fitted = Place;
			// Smaller letters may make the place around them smaller.
			if (bSame && !bGrew && Fits(Scale, Place, LayoutScale)) return;
			FittedText = Now;
			// Lines of another length may want another height. The text asks for it, and is made to fit what it gets then.
			if (bWraps && !bWaits && (!bSame || bOtherWidth))
			{
				SetScale(1);
				SetWrapTextAt(Place.X);
				bWaits = true;
				return;
			}
			bWaits = false;
			float Try = 1;
			while (!Fits(Try, Place, LayoutScale) && Try > Smallest) Try -= Less;
		}

	private:
		FSlateFontInfo Drawn;
		FVector2f Fitted = FVector2f::ZeroVector;
		FString FittedText;
		float Scale = 1;
		bool bWaits = false;

		void SetScale(float Value)
		{
			Scale = Value;
			FSlateFontInfo Smaller = Drawn;
			Smaller.Size = Drawn.Size * Scale;
			SetFont(Smaller);
		}

		bool Fits(float Value, const FVector2f& Place, float LayoutScale)
		{
			SetScale(Value);
			Set(LayoutScale);
			const FVector2D Size = STextBlock::ComputeDesiredSize(LayoutScale);
			// A height that comes from the lines is one line at least, whatever the text.
			const float Most = MostLines > 0 ? FMath::Min(Place.Y, MostLines * LineHeight * Value) : Place.Y;
			return Size.X <= Place.X + 0.5f && Size.Y <= FMath::Max(Most, LineHeight * Value) + 0.5f;
		}

		/** Slate counts lines in heights of the font as it is rounded at this scale, puts what is left below the letters, and
		 *  keeps room for outline and shadow, which here take none. */
		void Set(float LayoutScale)
		{
			if (LineHeight <= 0 || LayoutScale <= 0) return;
			const TSharedRef<FSlateFontMeasure> Measure = FSlateApplication::Get().GetRenderer()->GetFontMeasureService();
			const FSlateFontInfo Letters = GetFont();
			const float Outline = Letters.OutlineSettings.OutlineSize;
			const FVector2f Shade = GetShadowOffset();
			const float Height = Measure->GetMaxCharacterHeight(Letters, LayoutScale) / LayoutScale + FMath::Abs(Shade.Y) + Outline;
			const float Foot = -Measure->GetBaseline(Letters, LayoutScale) / LayoutScale + FMath::Min(0.f, Shade.Y) + Outline;
			const float Shift = Baseline * Scale - (Height - Foot);
			SetLineHeightPercentage(LineHeight * Scale / Height);
			SetApplyLineHeightToBottomLine(true);
			SetMargin(FMargin(FMath::Min(0.f, Shade.X) - Outline, Shift, -FMath::Max(0.f, Shade.X) - Outline, -Shift));
		}
	};
}

TSharedRef<SWidget> UStudioText::RebuildWidget()
{
	MyTextBlock = SNew(SStudioText);
	return MyTextBlock.ToSharedRef();
}

void UStudioText::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	if (!MyTextBlock) return;
	const TSharedRef<SStudioText> Shown = StaticCastSharedRef<SStudioText>(MyTextBlock.ToSharedRef());
	Shown->Limits = Size;
	Shown->LineHeight = LineHeight;
	Shown->Baseline = Baseline;
	Shown->MostLines = MostLines;
	Shown->bShrink = bShrink;
	Shown->bWraps = GetAutoWrapText();
	Shown->Restart(GetFont());
}
