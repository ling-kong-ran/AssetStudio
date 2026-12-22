#pragma once

#include "ActorFactories/ActorFactory.h"
#include "CoreMinimal.h"
#include "EditorReimportHandler.h"
#include "Factories/Factory.h"
#include "StudioEffectFactory.generated.h"

/** Turns an exported effect into an asset that can be dragged into a level. */
UCLASS()
class UStudioEffectFactory : public UFactory, public FReimportHandler
{
	GENERATED_BODY()

public:
	UStudioEffectFactory();
	virtual UObject* FactoryCreateBinary(UClass* Class, UObject* Parent, FName Name, EObjectFlags Flags, UObject* Context, const TCHAR* Type,
		const uint8*& Buffer, const uint8* BufferEnd, FFeedbackContext* Warn) override;
	virtual bool CanReimport(UObject* Object, TArray<FString>& OutFilenames) override;
	virtual void SetReimportPaths(UObject* Object, const TArray<FString>& NewPaths) override;
	virtual EReimportResult::Type Reimport(UObject* Object) override;
	virtual int32 GetPriority() const override { return ImportPriority; }
};

UCLASS()
class UStudioEffectActorFactory : public UActorFactory
{
	GENERATED_BODY()

public:
	UStudioEffectActorFactory();
	virtual bool CanCreateActorFrom(const FAssetData& Asset, FText& OutError) override;
	virtual void PostSpawnActor(UObject* Asset, AActor* NewActor) override;
	virtual UObject* GetAssetFromActorInstance(AActor* Actor) override;
};
