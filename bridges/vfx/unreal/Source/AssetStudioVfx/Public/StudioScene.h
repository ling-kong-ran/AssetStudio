#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "StudioScene.generated.h"

class ACameraActor;
class AStudioEffect;
class UAnimSequenceBase;
class UAudioComponent;
class USkeletalMeshComponent;
class USoundBase;

/** A body that plays a clip. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOVFX_API FStudioSceneMotion
{
	GENERATED_BODY()
	/** The actor with the skeletal mesh. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TObjectPtr<AActor> Body;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TObjectPtr<UAnimSequenceBase> Clip;
	/** Seconds after the start of the scene. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") float Start = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") float Speed = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") bool bLoop = true;
};

/** A place on an actor. */
USTRUCT(BlueprintType)
struct ASSETSTUDIOVFX_API FStudioScenePlace
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TObjectPtr<AActor> Actor;
	/** A bone or socket of the actor or of what is attached to it. The actor itself when empty. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") FName Bone;
	/** Centimetres along the axes of the bone or actor, whatever its scale. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") FVector Offset = FVector::ZeroVector;
};

USTRUCT(BlueprintType)
struct ASSETSTUDIOVFX_API FStudioSceneEffect
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TObjectPtr<AStudioEffect> Effect;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") float Start = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") bool bVisible = true;
	/** What the effect stays at. An effect without an actor here keeps its own place. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") FStudioScenePlace Holder;
	/** Stays where the holder was when the effect began. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") bool bDetachAtStart = false;
	/** What moves the outside places of the effect, by the names that GetPoints lists. Others move as in the preview. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TMap<FName, FStudioScenePlace> Points;
	bool bPlaced = false;
};

USTRUCT(BlueprintType)
struct ASSETSTUDIOVFX_API FStudioSceneSound
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TObjectPtr<USoundBase> Sound;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") float Start = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") float Volume = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") bool bMuted = false;
};

/**
 * Plays a scene of the director: characters, effects and sounds on one clock. The script of a scene bundle builds it.
 */
UCLASS()
class ASSETSTUDIOVFX_API AStudioScene : public AActor
{
	GENERATED_BODY()

public:
	AStudioScene();

	/** Seconds until the scene starts again. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene", meta = (ClampMin = 0)) float Duration = 6;
	/** The camera that effects shake. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TObjectPtr<ACameraActor> View;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TArray<FStudioSceneMotion> Motions;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TArray<FStudioSceneEffect> Effects;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Scene") TArray<FStudioSceneSound> Sounds;
#if WITH_EDITORONLY_DATA
	/** The moment shown in the level editor. */
	UPROPERTY(EditAnywhere, Category = "Preview", meta = (ClampMin = 0)) float PreviewSeconds = 0;
#endif

	/** Shows the scene as it is some seconds after its start. Sounds only start while the scene plays. */
	UFUNCTION(BlueprintCallable, Category = "Scene") void EvaluateAt(float Seconds);
	UFUNCTION(BlueprintPure, Category = "Scene") float GetElapsed() const { return Elapsed; }
	/** What is missing in the scene, empty when nothing is. */
	UFUNCTION(BlueprintPure, Category = "Scene") FString GetProblem() const { return Problem; }
	/** Where such a place is now. False when there is no such actor or bone. */
	UFUNCTION(BlueprintCallable, Category = "Scene") static bool FindPlace(const FStudioScenePlace& Place, FVector& Location);

	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaSeconds) override;
#if WITH_EDITOR
	virtual void PostEditChangeProperty(FPropertyChangedEvent& Event) override;
#endif

private:
	void Pose(float Seconds);
	void Sound(float From, float To);
	void Hush();
	bool Seek(const FStudioScenePlace& Place, const FString& WantedBy, FVector& Location);

	UPROPERTY(Transient) TArray<TObjectPtr<UAudioComponent>> Sounding;
	FTransform ViewStood;
	bool bViewKnown = false;
	float Elapsed = 0;
	FString Problem;
};
