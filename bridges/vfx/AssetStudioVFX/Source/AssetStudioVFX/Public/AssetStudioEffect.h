#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "Engine/EngineTypes.h"
#include "GameFramework/Actor.h"
#include "AssetStudioEffect.generated.h"

class UInstancedStaticMeshComponent;
class UProceduralMeshComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UStaticMesh;

/** Structural quality / LOD tier shared by card, volume and material-atlas effects. */
UENUM(BlueprintType)
enum class EAssetStudioQuality : uint8
{
    Low = 0 UMETA(DisplayName="Low"),
    Medium = 1 UMETA(DisplayName="Medium"),
    High = 2 UMETA(DisplayName="High"),
};

/**
 * An art pass (docs/VFX_EFFECT_MATERIAL.md) drawn as a real mesh: non-indexed triangles in
 * design axes and radii with the effect material baked into per-vertex colour and
 * coverage (RGBA), and per frame and piece x, y, z, quaternion x, y, z, w, scale x, y, z.
 */
USTRUCT()
struct FAssetStudioArtPass
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, Category="Art")
    FString Name;

    UPROPERTY(EditAnywhere, Category="Art")
    int32 Pieces = 0;

    /** -1 for an aura, drawn just before the layer's other pieces in the workshop. */
    UPROPERTY(EditAnywhere, Category="Art")
    int32 Order = 0;

    UPROPERTY(EditAnywhere, Category="Art")
    TArray<float> Vertices;

    UPROPERTY(EditAnywhere, Category="Art")
    TArray<float> Colors;

    UPROPERTY(EditAnywhere, Category="Art")
    TArray<float> Transforms;
};

/** Shared tracks, indexed by (frame * count + instance). Dimensions are in design radii. */
USTRUCT()
struct FAssetStudioLayer
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, Category="Layer")
    TObjectPtr<UMaterialInterface> Material;

    UPROPERTY(EditAnywhere, Category="Layer")
    int32 Count = 0;

    UPROPERTY(EditAnywhere, Category="Layer")
    bool bVertical = false;

    UPROPERTY(EditAnywhere, Category="Layer")
    TArray<float> Samples;

    UPROPERTY(EditAnywhere, Category="Layer")
    TArray<float> Azimuth;

    UPROPERTY(EditAnywhere, Category="Layer")
    TArray<float> Alpha;

    UPROPERTY(EditAnywhere, Category="Layer")
    TArray<int32> Cells;

    /** Rain endpoints in design coordinates. One row or one row per frame. */
    UPROPERTY(EditAnywhere, Category="Rain")
    TArray<float> Landing;

    UPROPERTY(EditAnywhere, Category="Rain")
    float Lift = 0.f;

    UPROPERTY(EditAnywhere, Category="Rain")
    bool bSplash = false;

    /**
     * Layer form (core_daemon/vfx_forms.py). Facing 0 draws the quad as posed, 1 along its
     * long axis toward the camera (a round glowing section seen end-on), 2 as a sprite
     * facing the camera with its in-plane angle. bFace turns the layer about its vertical
     * axis toward the camera. bShells adds depth shells and a centre glow (GlowMaterial).
     */
    UPROPERTY(EditAnywhere, Category="Form")
    int32 Facing = 0;

    /** Layer placement (core_daemon/vfx_design.py PLACE): turn in UE axes, lift in design radii. */
    UPROPERTY(EditAnywhere, Category="Form")
    FQuat PlaceRotation = FQuat::Identity;

    UPROPERTY(EditAnywhere, Category="Form")
    float PlaceLift = 0.f;

    UPROPERTY(EditAnywhere, Category="Form")
    bool bFace = false;

    UPROPERTY(EditAnywhere, Category="Form")
    bool bShells = false;

    UPROPERTY(EditAnywhere, Category="Form")
    bool bSprite = false;

    UPROPERTY(EditAnywhere, Category="Form")
    TObjectPtr<UMaterialInterface> GlowMaterial;

    /** bolt, slash or trail: a camera-facing ribbon with per-point width (RibbonMaterial). */
    UPROPERTY(EditAnywhere, Category="Form")
    FString Path;

    UPROPERTY(EditAnywhere, Category="Form")
    TObjectPtr<UMaterialInterface> RibbonMaterial;

    /** Bolt and slash polylines: x, y, z and half width per point, in design radii. */
    UPROPERTY(EditAnywhere, Category="Form")
    TArray<float> Lines;

    /** Points per polyline, and polylines per frame. Empty for trails rebuilt from Samples. */
    UPROPERTY(EditAnywhere, Category="Form")
    TArray<int32> Runs;

    UPROPERTY(EditAnywhere, Category="Form")
    TArray<int32> FrameRuns;

    /** False for art layers: their meshes replace the quads (a standing layer keeps its glow). */
    UPROPERTY(EditAnywhere, Category="Art")
    bool bQuads = true;

    UPROPERTY(EditAnywhere, Category="Art")
    TObjectPtr<UMaterialInterface> ArtMaterial;

    UPROPERTY(EditAnywhere, Category="Art")
    TArray<FAssetStudioArtPass> Art;

    /** Ambient particles (embers, sparks, flash, dust): opacity per frame and instance. */
    UPROPERTY(EditAnywhere, Category="Art")
    TArray<float> ParticleFades;

    /** Source layer id for impact/follow references. */
    UPROPERTY(EditAnywhere, Category="Layer")
    FString Id;

    /** True for secondary decorative particle layers spawned by an art/atmosphere layer (`artOf`). */
    UPROPERTY(EditAnywhere, Category="Layer")
    bool bSecondary = false;

    /** Authored impact response (`burst` or empty). */
    UPROPERTY(EditAnywhere, Category="Layer")
    FString ImpactResponse;

    /** Stream id this layer follows and halts on impact. */
    UPROPERTY(EditAnywhere, Category="Layer")
    FString FollowStream;
};

/** All textures and materials are referenced by cooked assets. No game-time file IO. */
UCLASS()
class ASSETSTUDIOVFX_API UAssetStudioClip : public UDataAsset
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, Category="Clip")
    TObjectPtr<UStaticMesh> Quad;

    UPROPERTY(EditAnywhere, Category="Clip")
    int32 Frames = 0;

    UPROPERTY(EditAnywhere, Category="Clip")
    bool bLoop = false;

    /** Authored hit/event frame (-1 if none). */
    UPROPERTY(EditAnywhere, Category="Clip")
    int32 EventFrame = -1;

    UPROPERTY(EditAnywhere, Category="Clip")
    TArray<FAssetStudioLayer> Layers;

    /** Depth shells: offsets along the normal in steps of ShellStep x the larger side. */
    UPROPERTY(EditAnywhere, Category="Form")
    TArray<float> ShellOffsets;

    UPROPERTY(EditAnywhere, Category="Form")
    TArray<float> ShellFades;

    UPROPERTY(EditAnywhere, Category="Form")
    float ShellStep = 0.02f;

    UPROPERTY(EditAnywhere, Category="Form")
    float GlowScale = 0.55f;

    UPROPERTY(EditAnywhere, Category="Form")
    float GlowOpacity = 0.3f;

    UPROPERTY(EditAnywhere, Category="Form")
    int32 TrailFrames = 24;

    UPROPERTY(EditAnywhere, Category="Form")
    float TrailGap = 0.3f;
};

/** One actor per playback. The clip is shared but time, transforms and materials are per actor. */
UCLASS(Blueprintable)
class ASSETSTUDIOVFX_API AAssetStudioEffect : public AActor
{
    GENERATED_BODY()

public:
    AAssetStudioEffect();

    UPROPERTY(EditDefaultsOnly, Category="Effect")
    TObjectPtr<UAssetStudioClip> Clip;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ExposeOnSpawn=true))
    FLinearColor Tint = FLinearColor::White;

    /** Multiplies opacity, including the animated alpha and tint alpha. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0", ExposeOnSpawn=true))
    float Intensity = 1.f;

    /** Seconds per cycle at speed 1. Zero uses the authored duration. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0", ExposeOnSpawn=true))
    float Duration = 0.f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0", ExposeOnSpawn=true))
    float Speed = 1.f;

    /** Radius in metres. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0.01", ExposeOnSpawn=true))
    float Radius = 1.f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ExposeOnSpawn=true))
    bool bAutoPlay = true;

    /** Structural LOD tier controlling depth shells, decorative layers, instance stride and volume steps. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ExposeOnSpawn=true))
    EAssetStudioQuality Quality = EAssetStudioQuality::High;

    /** Fade-out duration in seconds for soft Cancel(false). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Effect", meta=(ClampMin="0"))
    float CancelFadeDuration = 0.15f;

    /** Adapt spatial rain and ripples to the first blocking surface above the authored floor. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Rain", meta=(ExposeOnSpawn=true))
    bool bSceneContacts = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Rain", meta=(EditCondition="bSceneContacts"))
    TEnumAsByte<ECollisionChannel> RainTraceChannel = ECC_Visibility;

    /** Number of actual scene queries during the last draw, excluding cache hits. */
    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Transient, Category="Rain")
    int32 RainTraceCount = 0;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Transient, Category="Effect")
    bool bPlaying = false;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Transient, Category="Effect")
    float Frame = 0.f;

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Play();

    /** Start playback with optional seed override and world target/normal placement. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    void PlayAt(int32 SeedOverride, bool bHasTarget, FVector TargetLocation, FVector TargetNormal);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Trigger();

    /** Snap to the component or a named bone/socket and restart. Preserve world scale. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    bool AttachAndTrigger(USceneComponent* Parent, FName SocketName = NAME_None);

    /** Explicit gameplay hit hook: jumps to EventFrame if earlier and activates burst impact response. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    void TriggerHit(bool bHasImpact = false, FVector WorldPoint = FVector::ZeroVector, FVector WorldNormal = FVector::UpVector);

    /** Interrupt playback. Immediate stops and hides all visuals; soft cancel locks future layers and fades out. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    void Cancel(bool bImmediate = false);

    UFUNCTION(BlueprintCallable, Category="Effect")
    void Stop();

    /** Change structural quality tier and immediately update active shells, strides and companion volumes. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    void SetQuality(EAssetStudioQuality Tier);

    /** Hard-stop, hide visuals, clear transient buffers and restore default overrides without destroying cached components. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    void ResetForPool();

    /** Scrub in authored frames, preserving the current play/pause state. */
    UFUNCTION(BlueprintCallable, Category="Effect")
    void SeekFrame(float SampleFrame);

    bool IsStopped() const { return bStopped; }
    float GetCancelAlpha() const { return CancelAlpha; }
    float GetVolumeQualityScale() const;

    virtual void Tick(float DeltaSeconds) override;

protected:
    virtual void BeginPlay() override;

private:
    bool Prepare();
    void SetPlaybackFrame(float SampleFrame);
    void DrawFrame(int32 Index);
    void ApplyRain(const FAssetStudioLayer& Layer, int32 Sample, FTransform& Pose);
    bool ViewPoint(FVector& Out);
    FVector Turn(const FVector& V) const;
    void Face(const FAssetStudioLayer& Layer, FTransform& Pose, float Yaw, float& EndOn) const;
    void DrawRibbon(int32 Layer, int32 Index);

    /** Camera in actor space (cm) for the current draw; false without a player camera. */
    bool bHasView = false;
    FVector View = FVector::ZeroVector;
    FVector ViewRight = FVector::RightVector;
    FVector ViewUp = FVector::UpVector;
    bool bFaceLayer = false;
    int32 DrawnFrame = INDEX_NONE;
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
    FVector ManualHitPoint = FVector::ZeroVector;
    FVector ManualHitNormal = FVector::UpVector;
    bool bHasManualHitPoint = false;
    int32 SeedOverrideValue = -1;
    TArray<bool> LayerActiveAtCancel;

    struct FRainContact
    {
        FVector Point = FVector::ZeroVector;
        FVector Normal = FVector::ZeroVector;
    };
    TMap<FVector, FRainContact> RainContacts;
    FTransform RainTransform = FTransform::Identity;
    ECollisionChannel CachedChannel = ECC_Visibility;
    int32 RainFrame = INDEX_NONE;
    float RainAge = 0.f;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UInstancedStaticMeshComponent>> Batches;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UMaterialInstanceDynamic>> Materials;

    /** Per layer, null when unused. */
    UPROPERTY(Transient)
    TArray<TObjectPtr<UInstancedStaticMeshComponent>> Glows;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UMaterialInstanceDynamic>> GlowMaterials;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UProceduralMeshComponent>> Ribbons;

    UPROPERTY(Transient)
    TArray<TObjectPtr<UMaterialInstanceDynamic>> RibbonMaterials;

    TArray<FTransform> GlowPoses;
    TArray<float> Fades;
    TArray<float> EndOns;

    TArray<FTransform> Poses;

    /** Art meshes: one procedural mesh per piece, in layer and pass order. */
    UPROPERTY(Transient)
    TArray<TObjectPtr<UProceduralMeshComponent>> ArtPieces;

    /** Per layer, null without art passes. */
    UPROPERTY(Transient)
    TArray<TObjectPtr<UMaterialInstanceDynamic>> ArtMaterials;

    struct FArtView
    {
        int32 Layer = 0;
        int32 Pass = 0;
        int32 First = 0;
    };
    TArray<FArtView> ArtViews;

    void DrawArt(int32 Index);
};
