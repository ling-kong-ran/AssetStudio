#pragma once

#include "Blueprint/UserWidget.h"
#include "GameFramework/Actor.h"
#include "StudioShownScreen.generated.h"

/** How the level editor shows a screen over its picture. The editor module fills it in. */
struct ASSETSTUDIOUI_API FStudioScreenPreview
{
	TFunction<void(TSharedRef<SWidget>, int32)> Add;
	TFunction<void(TSharedRef<SWidget>)> Remove;
	/** Width by height of the picture inside of the view, 0 when it fills it. */
	TFunction<float()> Shape;
	static FStudioScreenPreview& Get();
};

/** A screen for a time line: its track says when it lies over the picture of the first player, or of the level editor. */
UCLASS()
class ASSETSTUDIOUI_API AStudioShownScreen : public AActor
{
	GENERATED_BODY()

public:
	AStudioShownScreen();
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Screen") TSubclassOf<UUserWidget> Screen;
	/** A higher one covers the lower ones. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Screen") int32 Order = 0;
	/** The track of a time line. */
	UPROPERTY(EditAnywhere, Interp, BlueprintReadWrite, BlueprintSetter = SetShown, Category = "Screen") bool bShown = false;
	UFUNCTION(BlueprintCallable, Category = "Screen") void SetShown(bool bValue);
	/** The screen while it is shown, for a game that wants to change what it says or hear its buttons. */
	UFUNCTION(BlueprintPure, Category = "Screen") UUserWidget* GetWidget() const { return Widget; }

	virtual void PostRegisterAllComponents() override;
	virtual void PostUnregisterAllComponents() override;
#if WITH_EDITOR
	virtual void PostEditChangeProperty(FPropertyChangedEvent& Event) override;
#endif

private:
	void Put();
	void Take();
	UPROPERTY(Transient) TObjectPtr<UUserWidget> Widget;
	TSharedPtr<SWidget> Frame;
	TWeakObjectPtr<UGameViewportClient> Viewport;
};
