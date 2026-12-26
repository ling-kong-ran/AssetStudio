#pragma once

#include "Components/PanelSlot.h"
#include "Components/PanelWidget.h"
#include "Components/SlateWrapperTypes.h"
#include "Widgets/SBoxPanel.h"
#include "StudioStackBox.generated.h"

/** Where the children of a row or column lie when they leave space free. */
UENUM(BlueprintType)
enum class EStudioJustify : uint8 { Start, Center, End, Between };

/** How a child lies in a Studio Stack Box. */
UCLASS()
class ASSETSTUDIOUI_API UStudioStackBoxSlot : public UPanelSlot
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout") FMargin Padding;
	/** As large as the child, or a share of the space the others leave. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout") FSlateChildSize Size = FSlateChildSize(ESlateSizeRule::Automatic);
	/** How small and how large it gets along the box. What it does not take goes to the others that fill. 0: no limit. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout", meta = (ClampMin = "0")) float Least = 0;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout", meta = (ClampMin = "0")) float Most = 0;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout") TEnumAsByte<EHorizontalAlignment> HorizontalAlignment = HAlign_Fill;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout") TEnumAsByte<EVerticalAlignment> VerticalAlignment = VAlign_Fill;

	void BuildSlot(SStackBox& Box);
	virtual void SynchronizeProperties() override;
	virtual void ReleaseSlateResources(bool bReleaseChildren) override;

private:
	SStackBox::FSlot* Slot = nullptr;
};

/** A row or column whose children can fill it up to a limit of their own, with free space between them where that is wanted. */
UCLASS(meta = (DisplayName = "Studio Stack Box"))
class ASSETSTUDIOUI_API UStudioStackBox : public UPanelWidget
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout") TEnumAsByte<EOrientation> Orientation = Orient_Horizontal;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Layout") EStudioJustify Justify = EStudioJustify::Start;

	virtual void SynchronizeProperties() override;
	virtual void ReleaseSlateResources(bool bReleaseChildren) override;

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
	virtual UClass* GetSlotClass() const override;
	virtual void OnSlotAdded(UPanelSlot* Added) override;
	virtual void OnSlotRemoved(UPanelSlot* Removed) override;

private:
	TSharedPtr<SStackBox> MyBox;
};
