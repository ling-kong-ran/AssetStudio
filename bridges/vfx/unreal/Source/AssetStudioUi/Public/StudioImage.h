#pragma once

#include "Components/Image.h"
#include "StudioLook.h"
#include "StudioImage.generated.h"

/** How a picture lies in a place of other proportions. */
UENUM(BlueprintType)
enum class EStudioFit : uint8
{
	Stretch,
	/** All of it can be seen. */
	Contain,
	/** Nothing of the place stays free. */
	Cover
};

/** A side of an image that follows the other one by the proportions of the picture. */
UENUM(BlueprintType)
enum class EStudioFollow : uint8 { Nothing, Width, Height };

/** An image that keeps the proportions of its picture. */
UCLASS(meta = (DisplayName = "Studio Image"))
class ASSETSTUDIOUI_API UStudioImage : public UImage
{
	GENERATED_BODY()
public:
	/** How large the picture is by itself is the image size of the brush. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") EStudioFit Fit = EStudioFit::Stretch;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") EStudioFollow Follow = EStudioFollow::Nothing;
	/** How far the picture goes past the image on every side, when it has the image size of the brush. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FMargin Reach;

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
};
