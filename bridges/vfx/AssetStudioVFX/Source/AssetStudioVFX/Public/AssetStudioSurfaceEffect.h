#pragma once

#include "CoreMinimal.h"
#include "AssetStudioEffect.h"
#include "Engine/DataAsset.h"
#include "GameFramework/Actor.h"
#include "AssetStudioSurfaceEffect.generated.h"

class UMaterialInstanceDynamic;
class UMaterialInterface;
class UStaticMesh;
class UStaticMeshComponent;

/** One vertex-animated material-atlas surface layer baked to RGBA16F textures. */
USTRUCT()
struct FAssetStudioSurfaceLayer
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, Category="Surface")
    FString Id;

    UPROPERTY(EditAnywhere, Category="Surface")
    TObjectPtr<UStaticMesh> StaticMesh;

    UPROPERTY(EditAnywhere, Category="Surface")
    TObjectPtr<UMaterialInterface> Material;

    UPROPERTY(EditAnywhere, Category="Surface")
    int32 StartFrame = 0;

    UPROPERTY(EditAnywhere, Category="Surface")
    int32 EndFrame = 0;

    UPROPERTY(EditAnywhere, Category="Surface")
    int32 Order = 0;

    UPROPERTY(EditAnywhere, Category="Surface")
    int32 Mode = 0;

    /** Structural LOD tier: 0 = primary, 1 = secondary, 2 = decorative particles. */
    UPROPERTY(EditAnywhere, Category="Surface")
    int32 LodTier = 0;

    UPROPERTY(EditAnywhere, Category="Surface")
    int32 Rig = 0;

    UPROPERTY(EditAnywhere, Category="Surface")
    float Luminous = 1.f;
};

/** Immutable cooked clip shared across instances of a material-atlas surface effect. */
UCLASS()
class ASSETSTUDIOVFX_API UAssetStudioSurfaceClip : public UDataAsset
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, Category="Clip")
    int32 Frames = 0;

    UPROPERTY(EditAnywhere, Category="Clip")
    bool bLoop = false;

    UPROPERTY(EditAnywhere, Category="Clip")
    int32 EventFrame = -1;

    UPROPERTY(EditAnywhere, Category="Clip")
    float Radius = 1.f;

    UPROPERTY(EditAnywhere, Category="Clip")
    float Intensity = 1.f;

    UPROPERTY(EditAnywhere, Category="Clip")
    TArray<FAssetStudioSurfaceLayer> Layers;
};

/** Runtime actor for material-atlas surface effects with unified gameplay API and LOD trimming. */
UCLASS(Blueprintable)
class ASSETSTUDIOVFX_API AAssetStudioSurfaceEffect : public AActor
{
    GENERATED_BODY()

public:
    AAssetStudioSurfaceEffect();

    UPROPERTY(EditDefaultsOnly, Category="Effect")
    TObjectPtr<UAssetStudioSurfaceClip> Clip;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ExposeOnSpawn=true))
    FLinearColor Tint = FLinearColor::White;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0", ExposeOnSpawn=true))
    float Intensity = 1.f;

    /** Seconds per cycle at speed 1. Zero uses the authored 30 Hz duration. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0", ExposeOnSpawn=true))
    float Duration = 0.f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0", ExposeOnSpawn=true))
    float Speed = 1.f;

    /** Radius in metres. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0.01", ExposeOnSpawn=true))
    float Radius = 1.f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ExposeOnSpawn=true))
    bool bAutoPlay = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ExposeOnSpawn=true))
    EAssetStudioQuality Quality = EAssetStudioQuality::High;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0"))
    float CancelFadeDuration = 0.15f;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Transient, Category="Effect")
    bool bPlaying = false;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Transient, Category="Effect")
    float Frame = 0.f;

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Play();

    UFUNCTION(BlueprintCallable, Category="Effect")
    void PlayAt(int32 SeedOverride, bool bHasTarget, FVector TargetLocation, FVector TargetNormal);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Trigger();

    UFUNCTION(BlueprintCallable, Category="Effect")
    bool AttachAndTrigger(USceneComponent* Parent, FName SocketName = NAME_None);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void TriggerHit(bool bHasImpact = false, FVector WorldPoint = FVector::ZeroVector, FVector WorldNormal = FVector::UpVector);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Cancel(bool bImmediate = false);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Stop();

    UFUNCTION(BlueprintCallable, Category="Effect")
    void SetQuality(EAssetStudioQuality Tier);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void ResetForPool();

    UFUNCTION(BlueprintCallable, Category="Effect")
    void SeekFrame(float SampleFrame);

    virtual void Tick(float DeltaSeconds) override;

protected:
    virtual void BeginPlay() override;

private:
    bool Prepare();
    void SetPlaybackFrame(float SampleFrame);
    void DrawFrame(int32 SampleIndex);
    float MarchStepsForQuality() const;

    bool bDefaultsCaptured = false;
    float DefaultRadius = 1.f;
    float DefaultIntensity = 1.f;
    bool bStopped = false;
    bool bCancelling = false;
    float CancelElapsed = 0.f;
    float CancelAlpha = 1.f;
    float CancelCutoffFrame = -1.f;
    bool bManualHit = false;
    float ManualHitFrame = -1.f;
    int32 SeedOverrideValue = -1;
    int32 DrawnFrame = INDEX_NONE;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UStaticMeshComponent>> Parts;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UMaterialInstanceDynamic>> Materials;
};
