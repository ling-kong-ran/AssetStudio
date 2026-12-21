#pragma once

#include "CoreMinimal.h"
#include "AssetStudioEffect.h"
#include "Components/SceneComponent.h"
#include "Engine/DataAsset.h"
#include "AssetStudioVolume.generated.h"

class ADirectionalLight;
class UDirectionalLightComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UStaticMesh;
class UStaticMeshComponent;
class UTexture;

/**
 * One ray-marched layer. Per 30 Hz sample and group: frame index, strength, amount,
 * steps, ignition, smoke cover, then x, y, z, yaw, width, height, depth per box in
 * design radii (design +X right, +Y up, +Z towards the viewer).
 */
USTRUCT()
struct FAssetStudioVolumeTrack
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, Category="Volume")
    TObjectPtr<UMaterialInterface> Material;

    /** One gas volume texture per frame, at least two: X, Y, Z = design X, Y, Z of the box. */
    UPROPERTY(EditAnywhere, Category="Volume")
    TArray<TObjectPtr<UTexture>> Frames;

    UPROPERTY(EditAnywhere, Category="Volume")
    FLinearColor Tint = FLinearColor::White;

    /** Smoke colour multipliers of the gas (manifest `smoke`). */
    UPROPERTY(EditAnywhere, Category="Volume")
    FLinearColor SmokeShade = FLinearColor(1.f, 1.f, 1.f, 0.f);

    UPROPERTY(EditAnywhere, Category="Volume")
    bool bFire = false;

    UPROPERTY(EditAnywhere, Category="Volume")
    bool bBurst = false;

    UPROPERTY(EditAnywhere, Category="Volume")
    bool bFogBank = false;

    UPROPERTY(EditAnywhere, Category="Volume")
    bool bBand = false;

    /** Authored layer index used for sorting against the card layers. */
    UPROPERTY(EditAnywhere, Category="Volume")
    int32 Order = 0;

    UPROPERTY(EditAnywhere, Category="Volume")
    int32 Groups = 0;

    UPROPERTY(EditAnywhere, Category="Volume")
    int32 Boxes = 0;

    UPROPERTY(EditAnywhere, Category="Volume")
    TArray<float> Samples;

    /** Layer placement (core_daemon/vfx_design.py PLACE): turn in UE axes, lift in design radii. */
    UPROPERTY(EditAnywhere, Category="Volume")
    FQuat PlaceRotation = FQuat::Identity;

    UPROPERTY(EditAnywhere, Category="Volume")
    float PlaceLift = 0.f;
};

UCLASS()
class ASSETSTUDIOVOLUME_API UAssetStudioVolumeClip : public UDataAsset
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, Category="Volume")
    TObjectPtr<UStaticMesh> Cube;

    UPROPERTY(EditAnywhere, Category="Volume")
    int32 Frames = 0;

    /** Authored layer index of each card layer of the effect clip, in batch order. */
    UPROPERTY(EditAnywhere, Category="Volume")
    TArray<int32> Cards;

    UPROPERTY(EditAnywhere, Category="Volume")
    TArray<FAssetStudioVolumeTrack> Tracks;
};

/** Draws the volume layers of the owning effect at its current frame, radius, tint and intensity. */
UCLASS(ClassGroup=FX, meta=(BlueprintSpawnableComponent))
class ASSETSTUDIOVOLUME_API UAssetStudioVolumeComponent : public USceneComponent
{
    GENERATED_BODY()

public:
    UAssetStudioVolumeComponent();

    /** Step multiplier. 1 uses the workshop's step count. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Volume", meta=(ClampMin="0.25", ClampMax="2"))
    float Quality = 1.f;

    /** Main light. Empty uses the atmosphere sun, then the brightest directional light. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Volume")
    TObjectPtr<ADirectionalLight> KeyLight;

    /** Stop the march at opaque geometry, so the gas meets walls and floors softly. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Volume")
    bool bDepthClip = true;

    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

private:
    bool Prepare(const UAssetStudioVolumeClip* Clip);
    UDirectionalLightComponent* FindKey(float DeltaTime);

    UPROPERTY(Transient)
    TArray<TObjectPtr<UStaticMeshComponent>> Boxes;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UMaterialInstanceDynamic>> Materials;

    TWeakObjectPtr<UDirectionalLightComponent> Found;
    float Search = 0.f;
    bool bRanked = false;
};

/** AAssetStudioEffect with ray-marched fire and smoke. */
UCLASS(Blueprintable)
class ASSETSTUDIOVOLUME_API AAssetStudioVolumeEffect : public AAssetStudioEffect
{
    GENERATED_BODY()

public:
    AAssetStudioVolumeEffect();

    UPROPERTY(EditDefaultsOnly, Category="Effect")
    TObjectPtr<UAssetStudioVolumeClip> VolumeClip;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="Effect")
    TObjectPtr<UAssetStudioVolumeComponent> Volume;
};
