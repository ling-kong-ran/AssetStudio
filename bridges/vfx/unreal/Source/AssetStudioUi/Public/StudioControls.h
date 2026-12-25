#pragma once

#include "Components/Button.h"
#include "Components/CheckBox.h"
#include "Components/EditableTextBox.h"
#include "Components/ProgressBar.h"
#include "Components/Slider.h"
#include "Input/Events.h"
#include "Input/Reply.h"
#include "StudioLook.h"
#include "StudioControls.generated.h"

/** Direction in which a value grows. */
UENUM(BlueprintType)
enum class EStudioToward : uint8 { Right, Left, Up, Down };

/** Where the track of a slider or progress runs in it. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioRail
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Rail") EStudioToward Toward = EStudioToward::Right;
	/** Free space between the control and the track. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Rail") FMargin Padding;
	/** How thick the track is. 0: as thick as there is room. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Rail", meta = (ClampMin = "0")) float Thickness = 0;

	bool IsUpright() const { return Toward == EStudioToward::Up || Toward == EStudioToward::Down; }
	/** Length of the track in a control of this size. */
	float Length(FVector2f Size) const;
	/** A piece of the track: `Start` from where the value begins, `Across` thick or as thick as the track when 0. */
	FGeometry Piece(const FGeometry& Control, float Start, float Length, float Across = 0) const;
	/** How far along the track a place in the control is. */
	float Along(const FGeometry& Control, FVector2f Local) const;
};

/** A button that also has a look for the focus and moves smoothly between its looks. The brushes for normal, hovered, pressed
 *  and disabled are in its style, everything else in States. */
UCLASS(meta = (DisplayName = "Studio Button"))
class ASSETSTUDIOUI_API UStudioButton : public UButton
{
	GENERATED_BODY()
public:
	UStudioButton();
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow Shadow;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Edge;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioStates States;
	virtual void SynchronizeProperties() override;
	static void AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector);

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
private:
	void Step();
	FStudioLook Look;
};

/** A switch with a look for the focus. Its content is a child, and its brushes are in the style, as for a button. */
UCLASS(meta = (DisplayName = "Studio Toggle"))
class ASSETSTUDIOUI_API UStudioToggle : public UCheckBox
{
	GENERATED_BODY()
public:
	UStudioToggle();
	/** Of the toggles of a screen with the same group only one is on. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Behavior") FName Group;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow Shadow;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Edge;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioStates States;
	virtual void SynchronizeProperties() override;
	static void AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector);

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
private:
	void Toggled(ECheckBoxState Now);
	void SwitchOthersOff();
	void Step();
	FStudioLook Look;
	bool bWasOn = false;
};

/** A text to type in, with a look for hover, focus and disabled. The brushes for normal, hovered and focused are in its style. */
UCLASS(meta = (DisplayName = "Studio Input"))
class ASSETSTUDIOUI_API UStudioInput : public UEditableTextBox
{
	GENERATED_BODY()
public:
	UStudioInput();
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance", meta = (InlineEditConditionToggle)) bool bOverride_HintColor = false;
	/** Color of the hint, if it is not the one of the text, which is in the style. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance", meta = (EditCondition = "bOverride_HintColor")) FLinearColor HintColor = FLinearColor::Gray;
	/** Characters a person may type. 0: as many as they like. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Content", meta = (ClampMin = "0")) int32 MostCharacters = 0;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow Shadow;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Edge;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioStates States;
	virtual void SynchronizeProperties() override;
	static void AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector);

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
	virtual void HandleOnTextChanged(const FText& Now) override;
private:
	FMargin Inset() const;
	FReply Typed(const FGeometry& Geometry, const FCharacterEvent& Letter);
	void Step();
	FStudioLook Look;
};

/** A slider with a filled part, in any direction. Track and thumb are the bar and thumb images of its style. Without a step
 *  size, keyboard and pad move it by a twentieth of its range. */
UCLASS(meta = (DisplayName = "Studio Slider"))
class ASSETSTUDIOUI_API UStudioSlider : public USlider
{
	GENERATED_BODY()
public:
	UStudioSlider();
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioRail Rail;
	/** The control itself, behind its track. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Background;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow Shadow;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Edge;
	/** The part of the track up to the value. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Bar;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow ThumbShadow;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioStates States;
	virtual void SynchronizeProperties() override;
	static void AddReferencedObjects(UObject* InThis, FReferenceCollector& Collector);

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
private:
	void Step();
	FStudioLook Look;
};

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FStudioProgressChanged, float, Value);

/** A progress bar with a range of its own. Track and bar are the background and fill images of its style. */
UCLASS(meta = (DisplayName = "Studio Progress"))
class ASSETSTUDIOUI_API UStudioProgress : public UProgressBar
{
	GENERATED_BODY()
public:
	UStudioProgress();
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Progress") float MinValue = 0;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Progress") float MaxValue = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, BlueprintSetter = SetValue, Category = "Progress") float Value = 0;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioRail Rail;
	/** The control itself, behind its track. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Background;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow Shadow;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Edge;
	UPROPERTY(BlueprintAssignable, Category = "Progress") FStudioProgressChanged OnValueChanged;

	UFUNCTION(BlueprintCallable, BlueprintSetter, Category = "Progress") void SetValue(float NewValue);
	virtual void SynchronizeProperties() override;

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
};
