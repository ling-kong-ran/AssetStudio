#pragma once

#include "Factories/Factory.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "StudioInterface.generated.h"

/** Makes the assets of an interface: pictures, fonts, texts, and a widget blueprint for every part and screen.
 *
 *  The file is JSON, {"version": 1, "assets": [...]}, and names pictures and fonts that lie beside it. Assets come after those
 *  they use. "{root}" stands for the folder they go to. An asset that is there already becomes the new one and stays the same
 *  asset for whatever uses it. Properties are set by their names; one that Unreal does not know stops everything, and nothing
 *  is saved. A font can name faces without a file, for people to put in; what they put in stays. */
UCLASS()
class UStudioInterface : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	/** `Folder`: like /Game/Menus. Returns what went wrong, or nothing, and the paths of the assets, the screens last. */
	UFUNCTION(BlueprintCallable, Category = "AssetStudio") static FString Build(const FString& File, const FString& Folder, TArray<FString>& Assets);
	/** Names that no widget of a screen can have, because the screen itself has something of that name. */
	UFUNCTION(BlueprintPure, Category = "AssetStudio") static TArray<FString> TakenNames();
};

/** For a file dropped into the content browser. */
UCLASS()
class UStudioInterfaceFactory : public UFactory
{
	GENERATED_BODY()
public:
	UStudioInterfaceFactory();
	virtual UObject* FactoryCreateFile(UClass* Class, UObject* Parent, FName Name, EObjectFlags Flags, const FString& File, const TCHAR* Parms, FFeedbackContext* Warn, bool& bCancelled) override;
};
