#include "StudioGradient.h"

namespace
{
	/** Whether it runs along a side, where a strip of the picture is enough. */
	bool IsStraight(float Angle)
	{
		return FMath::IsNearlyZero(FMath::Fmod(Angle, 90.f), 1e-3f) || FMath::IsNearlyEqual(FMath::Abs(FMath::Fmod(Angle, 90.f)), 90.f, 1e-3f);
	}
}

FBox2f UStudioGradient::Region(FVector2f Size) const
{
	if (bRadial || IsStraight(Angle)) return FBox2f(FVector2f::ZeroVector, FVector2f::UnitVector);
	float Sine, Cosine;
	FMath::SinCos(&Sine, &Cosine, FMath::DegreesToRadians(Angle));
	const float Along = FMath::Abs(Size.X * Cosine), Down = FMath::Abs(Size.Y * Sine);
	const float Share = Along / FMath::Max(Along + Down, UE_SMALL_NUMBER);
	// The picture holds the color for x + y, so a corner of it with these sides runs through all of them once.
	FBox2f Part(ForceInit);
	Part.Min = FVector2f(Cosine >= 0 ? 0 : Share, Sine >= 0 ? 0 : 1 - Share);
	Part.Max = FVector2f(Cosine >= 0 ? Share : 0, Sine >= 0 ? 1 - Share : 0);
	Part.bIsValid = true;
	return Part;
}

FLinearColor UStudioGradient::Middle() const
{
	FLinearColor Sum(0, 0, 0, 0);
	for (const FStudioStop& Stop : Stops) Sum += Stop.Color;
	return Sum / FMath::Max(Stops.Num(), 1);
}

FSlateAtlasData UStudioGradient::GetSlateAtlasData() const
{
	return FSlateAtlasData(Picture, FVector2D::ZeroVector, FVector2D::UnitVector);
}

#if WITH_EDITOR
namespace
{
	float Encoded(float Value)
	{
		return Value <= 0.0031308f ? Value * 12.92f : 1.055f * FMath::Pow(Value, 1 / 2.4f) - 0.055f;
	}

	/** Mixed as a browser does it: in the values of the screen, and multiplied with the alpha. */
	FColor At(const TArray<FStudioStop>& Stops, float T)
	{
		int32 Next = 0;
		while (Next < Stops.Num() && Stops[Next].Position < T) ++Next;
		const FStudioStop& B = Stops[FMath::Min(Next, Stops.Num() - 1)];
		const FStudioStop& A = Stops[FMath::Max(Next - 1, 0)];
		const float Way = B.Position > A.Position ? FMath::Clamp((T - A.Position) / (B.Position - A.Position), 0.f, 1.f) : 1.f;
		const float Alpha = FMath::Lerp(A.Color.A, B.Color.A, Way);
		const auto Part = [&](float X, float Y)
		{
			const float Mixed = Alpha > 0 ? FMath::Lerp(Encoded(X) * A.Color.A, Encoded(Y) * B.Color.A, Way) / Alpha : Encoded(X);
			return uint8(FMath::RoundToInt(FMath::Clamp(Mixed, 0.f, 1.f) * 255));
		};
		return FColor(Part(A.Color.R, B.Color.R), Part(A.Color.G, B.Color.G), Part(A.Color.B, B.Color.B), uint8(FMath::RoundToInt(FMath::Clamp(Alpha, 0.f, 1.f) * 255)));
	}
}

void UStudioGradient::PostEditChangeProperty(FPropertyChangedEvent& Event)
{
	Super::PostEditChangeProperty(Event);
	if (Stops.IsEmpty()) return;
	const bool bStraight = !bRadial && IsStraight(Angle);
	const int32 Turn = bStraight ? (FMath::RoundToInt(Angle / 90) % 4 + 4) % 4 : 0;
	const int32 Width = bStraight ? (Turn % 2 ? 1 : 512) : 256, Height = bStraight ? (Turn % 2 ? 512 : 1) : 256;
	TArray<FColor> Pixels;
	Pixels.Reserve(Width * Height);
	for (int32 Y = 0; Y < Height; ++Y)
	{
		for (int32 X = 0; X < Width; ++X)
		{
			const float U = (X + 0.5f) / Width, V = (Y + 0.5f) / Height;
			const float Way = Turn % 2 ? V : U;
			Pixels.Add(At(Stops, bRadial ? 2 * FVector2f(U - 0.5f, V - 0.5f).Size() : bStraight ? (Turn < 2 ? Way : 1 - Way) : U + V));
		}
	}
	if (!Picture) Picture = NewObject<UTexture2D>(this, TEXT("Picture"));
	Picture->PreEditChange(nullptr);
	Picture->Source.Init(Width, Height, 1, 1, TSF_BGRA8, reinterpret_cast<const uint8*>(Pixels.GetData()));
	Picture->SRGB = true;
	Picture->MipGenSettings = TMGS_NoMipmaps;
	Picture->CompressionSettings = TC_EditorIcon;
	Picture->LODGroup = TEXTUREGROUP_UI;
	Picture->AddressX = Picture->AddressY = TA_Clamp;
	Picture->NeverStream = true;
	Picture->PostEditChange();
}
#endif
