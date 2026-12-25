#pragma once

#include "CoreMinimal.h"
#include "Engine/Texture2D.h"
#include "Slate/SlateTextureAtlasInterface.h"
#include "StudioGradient.generated.h"

USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioStop
{
	GENERATED_BODY()
	/** From 0 at the beginning to 1 at the end. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gradient", meta = (ClampMin = "0", ClampMax = "1")) float Position = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gradient") FLinearColor Color = FLinearColor::White;
};

/** A gradient as an image for brushes. Boxes and controls of AssetStudio run it from corner to corner in the size they have;
 *  other widgets show the picture as it is. */
UCLASS(BlueprintType)
class ASSETSTUDIOUI_API UStudioGradient : public UObject, public ISlateTextureAtlasInterface
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gradient") TArray<FStudioStop> Stops;
	/** Runs from the middle to the edges. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gradient") bool bRadial = false;
	/** 0 runs to the right, 90 down. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gradient", meta = (EditCondition = "!bRadial")) float Angle = 0;

	/** The part of the picture that a box of this size shows. */
	FBox2f Region(FVector2f Size) const;
	/** Between all of its stops. */
	FLinearColor Middle() const;
	virtual FSlateAtlasData GetSlateAtlasData() const override;

#if WITH_EDITOR
	virtual void PostEditChangeProperty(FPropertyChangedEvent& Event) override;
#endif

private:
	/** Painted from the stops in the editor. */
	UPROPERTY() TObjectPtr<UTexture2D> Picture;
};
