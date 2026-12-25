#pragma once

#include "Blueprint/UserWidget.h"
#include "Engine/DataAsset.h"
#include "Internationalization/PolyglotTextData.h"
#include "StudioWidget.generated.h"

/** A value of a part that belongs to a widget inside of it. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioSetting
{
	GENERATED_BODY()
	/** The variable of the part. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Setting") FName Variable;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Setting") FString Widget;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Setting") FName Property;
	/** The property is one of the slot the widget lies in. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Setting") bool bSlot = false;
};

/** A part of an interface that can be used many times: what is different each time is a variable of it. */
UCLASS(Abstract, Blueprintable)
class ASSETSTUDIOUI_API UStudioWidget : public UUserWidget
{
	GENERATED_BODY()
public:
	/** The same for all of its uses. */
	UPROPERTY(EditDefaultsOnly, BlueprintReadOnly, AdvancedDisplay, Category = "Studio") TArray<FStudioSetting> Settings;

	/** A widget by its name; "Slot_3/Icon" is the widget Icon in the part Slot_3. Nothing when there is none. */
	UFUNCTION(BlueprintPure, Category = "Studio") UWidget* FindWidget(const FString& Path) const;
	/** Where a widget lies in this one, as an upright rectangle in pixels. Not valid when there is none. */
	UFUNCTION(BlueprintPure, Category = "Studio") FBox2D RectOf(const FString& Path) const;
	/** Puts the variables that changed since the last time into the widgets. Call it after changing one while the game runs. */
	UFUNCTION(BlueprintCallable, Category = "Studio") void ApplySettings();

	static UWidget* Find(const UUserWidget& Within, const FString& Path);
	/** False when the two properties do not hold the same kind of value. */
	static bool Copy(const FProperty& From, const UObject& Source, const FProperty& To, UObject& Target);
	/** The screen that a widget is part of; without one, the outermost user widget. */
	static UUserWidget* ScreenOf(const UWidget& Widget);

	virtual bool Initialize() override;
	virtual void SynchronizeProperties() override;

private:
	void Apply(bool bAll);
	TMap<FName, FString> Applied;  // variables that are not as they were when the part was made, with what the widgets got
};

/** Translations of the texts of an interface. The texts themselves are in the string table. */
UCLASS(BlueprintType)
class ASSETSTUDIOUI_API UStudioTexts : public UDataAsset
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Texts") TArray<FPolyglotTextData> Texts;
	/** From now on the texts follow the language of the game. */
	void Register();
private:
	bool bRegistered = false;
};

/** Where keyboard and pad go from a control. While the one they lead to cannot have the focus, they go to the nearest one. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOUI_API FStudioLink
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Link") FString From;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Link") EUINavigation Way = EUINavigation::Next;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Link") FString To;
};

/** A whole screen. It is laid out in the size it was drawn for and scaled to the place it gets. */
UCLASS(Abstract, Blueprintable)
class ASSETSTUDIOUI_API UStudioScreen : public UStudioWidget
{
	GENERATED_BODY()
public:
	/** Sizes the screen was drawn for. The one whose proportions are nearest to the place counts. */
	UPROPERTY(EditDefaultsOnly, BlueprintReadOnly, Category = "Studio") TArray<FVector2D> Sizes;
	/** Off: the screen fills its place without being scaled by itself. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Studio") bool bScaled = true;
	/** Has the focus when the screen opens, by the name FindWidget takes. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Studio") FString FirstFocus;
	UPROPERTY(EditDefaultsOnly, BlueprintReadOnly, Category = "Studio") TArray<FStudioLink> Links;
	UPROPERTY(EditDefaultsOnly, BlueprintReadOnly, Category = "Studio") TObjectPtr<UStudioTexts> Texts;

	virtual bool Initialize() override;

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
	virtual void NativeConstruct() override;
	virtual FNavigationReply NativeOnNavigation(const FGeometry& Geometry, const FNavigationEvent& Event, const FNavigationReply& Otherwise) override;
};
