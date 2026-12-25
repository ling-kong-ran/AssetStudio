#pragma once

#include "CoreMinimal.h"
#include "Styling/SlateBrush.h"
#include "StudioLook.generated.h"

class FReferenceCollector;
class FSlateWindowElementList;
class SWidget;
class UWidget;
struct FGeometry;

/** What a control can be in. Several at once show in this order, later ones over earlier ones. */
UENUM(BlueprintType)
enum class EStudioState : uint8 { Selected, Hover, Focused, Pressed, Disabled };

UENUM(BlueprintType)
enum class EStudioEase : uint8 { Linear, In, Out, Smooth };

/** Limits for the size of a widget, which otherwise is as large as what is in it. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioSize
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Size") FVector2D Least = FVector2D::ZeroVector;
	/** 0: no limit. The same as Least: always this size. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Size") FVector2D Most = FVector2D::ZeroVector;

	FVector2D Of(FVector2D Content) const;
};

/** A picture around a box whose edges keep their size. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioShadow
{
	GENERATED_BODY()
	FStudioShadow() { Image.DrawAs = ESlateBrushDrawType::NoDrawType; }
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Shadow") FSlateBrush Image;
	/** How far the picture goes past the box. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Shadow") FMargin Reach;
};

/** What a state changes on one widget. Only what is ticked changes. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioChange
{
	GENERATED_BODY()
	FStudioChange() { Edge.DrawAs = ESlateBrushDrawType::NoDrawType; }
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change") EStudioState State = EStudioState::Hover;
	/** Name of a widget of the same blueprint; empty for the control itself. "Icon/Shape" is the widget Shape in the part Icon. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change") FString Widget;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Fill = false;
	/** Color and picture of the box, or the picture of an image. Its outline does not count. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Fill")) FSlateBrush Fill;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Line = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Line")) FLinearColor LineColor = FLinearColor::Transparent;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Line")) float LineWidth = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Edge = false;
	/** Picture of a line that is not the same on all sides. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Edge")) FSlateBrush Edge;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Shadow = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Shadow")) FStudioShadow Shadow;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Ink = false;
	/** Color of a text or image. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Ink")) FLinearColor Ink = FLinearColor::White;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Opacity = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Opacity")) float Opacity = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Scale = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Scale")) float Scale = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (InlineEditConditionToggle)) bool bOverride_Move = false;
	/** To the right and down, from where the widget is at rest. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Change", meta = (EditCondition = "bOverride_Move")) FVector2D Move = FVector2D::ZeroVector;
};

/** What the states of a control change besides the brushes in its style, and how long it takes. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioStates
{
	GENERATED_BODY()
	/** From top to bottom, later ones over earlier ones. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "States", meta = (TitleProperty = "{State} {Widget}")) TArray<FStudioChange> Changes;
	/** How long it takes to get from one look to another. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "States", meta = (ClampMin = "0")) float Seconds = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "States") EStudioEase Ease = EStudioEase::Out;
};

/** How a widget looks at one moment. Scale and Move come on top of the widget's own transform. */
struct ASSETSTUDIOUI_API FStudioFace
{
	FStudioFace();
	FSlateBrush Fill;
	FSlateBrush Edge;
	FStudioShadow Shadow;
	FLinearColor Ink = FLinearColor::White;
	float Opacity = 1;
	float Scale = 1;
	FVector2D Move = FVector2D::ZeroVector;
};

/** A brush that the style of a control has for one of its states. */
struct FStudioSlot
{
	EStudioState State;
	const FSlateBrush* Look;
	/** What the style has without the state. Only what is different between the two counts. */
	const FSlateBrush* Rest;
	/** Whether the slot is for the control being switched on or off. */
	TOptional<bool> Selected;
};

/** Brings a control and what is inside of it from one look to the next. What the game gives a widget meanwhile counts as its
 *  look without any state from then on. The control has to report what it holds: a material that belongs to a widget would
 *  otherwise go while it is shown, and if this held it by itself, the widget would never go. */
class ASSETSTUDIOUI_API FStudioLook
{
public:
	/** `Fill` and `Rest`: the control itself without any state. `Fill` and the slots point into its style, which has to stay where it is. */
	void Start(UWidget& Control, const FStudioStates& States, const FSlateBrush& Fill, const FStudioFace& Rest, TArray<FStudioSlot> Slots);
	/** `Now`: a bit for every EStudioState. True when something looks different from the last time. */
	bool Step(uint8 Now);
	bool HasLookFor(EStudioState State) const;
	/** The control itself, for its own painting. */
	FStudioFace Shown;

	static uint8 Bit(EStudioState State) { return uint8(1) << uint8(State); }
	/** The states of a Slate widget. `bAround`: what it lies in is enabled. The focus counts after a mouse click only `bAlways`. */
	static uint8 StatesOf(const SWidget& Widget, bool bAround, bool bPressed, bool bSelected, bool bAlways);

	void AddReferencedObjects(FReferenceCollector& Collector);

private:
	struct FPart
	{
		TWeakObjectPtr<UWidget> Widget;
		FString Path;
		FStudioFace Rest, From, To, Now;
		FVector2D Scale = FVector2D::UnitVector, Place = FVector2D::ZeroVector;
		uint8 Fields = 0;
	};
	void Change(FStudioFace& Face, const FStudioChange& Row) const;
	void ChangeOwn(FStudioFace& Face, uint8 Now) const;
	void Put(const FPart& Part) const;
	static void Notice(FPart& Part);

	FStudioStates States;
	const FSlateBrush* Fill = nullptr;
	TArray<FStudioSlot> Slots;
	TArray<FSlateBrush> Seen;  // of the slots, to notice when the game changes the style
	TArray<FPart> Parts;  // the control itself is the first one
	TWeakObjectPtr<UWidget> Control;
	double Began = 0;
	uint8 Last = 0;
	bool bMoving = false, bFresh = true;
};

/** Paints a box as the interface was drawn: gradients in any direction, lines that let the fill through, corners that are
 *  never rounder than the box is large. */
class ASSETSTUDIOUI_API FStudioPainter
{
public:
	int32 Paint(FSlateWindowElementList& Out, int32 Layer, const FGeometry& Geometry, const FStudioFace& Face, const FLinearColor& Tint) const;
	int32 Box(FSlateWindowElementList& Out, int32 Layer, const FGeometry& Geometry, const FSlateBrush& Brush, const FLinearColor& Tint) const;
	int32 Shadow(FSlateWindowElementList& Out, int32 Layer, const FGeometry& Geometry, const FStudioShadow& Soft, const FLinearColor& Tint) const;
	/** Cuts off what is painted from here on along round corners. The caller takes as many clips away again as this returns. */
	static int32 Clip(FSlateWindowElementList& Out, const FGeometry& Geometry, FVector4f Radii);
};
