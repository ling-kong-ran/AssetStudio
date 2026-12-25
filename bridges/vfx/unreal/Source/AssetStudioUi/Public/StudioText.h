#pragma once

#include "Components/TextBlock.h"
#include "StudioLook.h"
#include "StudioText.generated.h"

/** A text whose lines are as high as they were drawn, whatever the scale of the screen, and that can shrink to fit. */
UCLASS(meta = (DisplayName = "Studio Text"))
class ASSETSTUDIOUI_API UStudioText : public UTextBlock
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	/** From one line to the next. 0: as the font has it. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance", meta = (ClampMin = "0")) float LineHeight = 0;
	/** From the top of a line to the foot of its letters. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance", meta = (EditCondition = "LineHeight > 0")) float Baseline = 0;
	/** 0: as many as there are. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance", meta = (ClampMin = "0")) int32 MostLines = 0;
	/** Makes the letters smaller, down to half, when the text does not fit. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") bool bShrink = false;

	virtual void SynchronizeProperties() override;

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
};
