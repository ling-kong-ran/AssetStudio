#include "AssetStudioVolume.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, AssetStudioVolume)

AAssetStudioVolumeEffect::AAssetStudioVolumeEffect()
{
    Volume = CreateDefaultSubobject<UAssetStudioVolumeComponent>(TEXT("Volume"));
    Volume->SetupAttachment(GetRootComponent());
}

UAssetStudioVolumeComponent::UAssetStudioVolumeComponent()
{
    PrimaryComponentTick.bCanEverTick = true;
    PrimaryComponentTick.bStartWithTickEnabled = true;
    // After the effect actor advanced its frame.
    PrimaryComponentTick.TickGroup = TG_PostUpdateWork;
}

bool UAssetStudioVolumeComponent::Prepare(const UAssetStudioVolumeClip* Clip)
{
    if (!Boxes.IsEmpty())
    {
        return true;
    }
    if (!Clip->Cube || Clip->Frames <= 0)
    {
        return false;
    }
    for (const FAssetStudioVolumeTrack& Track : Clip->Tracks)
    {
        if (!Track.Material || Track.Frames.Num() < 2 || Track.Groups <= 0 || Track.Boxes <= 0 ||
            Track.Samples.Num() != (int64(Clip->Frames) + 1) * Track.Groups * (6 + 7 * Track.Boxes))
        {
            return false;
        }
    }
    for (const FAssetStudioVolumeTrack& Track : Clip->Tracks)
    {
        for (int32 k = 0; k < Track.Groups * Track.Boxes; ++k)
        {
            auto* Box = NewObject<UStaticMeshComponent>(GetOwner(), NAME_None, RF_Transient);
            Box->SetupAttachment(this);
            Box->SetMobility(EComponentMobility::Movable);
            Box->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            Box->SetCanEverAffectNavigation(false);
            Box->SetCastShadow(false);
            // Card layers sort at 2 * index, volumes at 2 * index + 1, as authored.
            Box->SetTranslucentSortPriority(2 * Track.Order + 1);
            Box->SetStaticMesh(Clip->Cube);
            Box->SetVisibility(false);
            Box->RegisterComponent();
            UMaterialInstanceDynamic* Mid = Box->CreateDynamicMaterialInstance(0, Track.Material);
            Mid->SetScalarParameterValue(TEXT("Fire"), Track.bFire ? 1.f : 0.f);
            Mid->SetScalarParameterValue(TEXT("Burst"), Track.bBurst ? 1.f : 0.f);
            Mid->SetScalarParameterValue(TEXT("FogBank"), Track.bFogBank ? 1.f : 0.f);
            Mid->SetScalarParameterValue(TEXT("Band"), Track.bBand ? 1.f : 0.f);
            Mid->SetVectorParameterValue(TEXT("Tint"), Track.Tint);
            Mid->SetVectorParameterValue(TEXT("SmokeShade"), Track.SmokeShade);
            Mid->SetScalarParameterValue(TEXT("Variation"), FMath::Fmod((k % Track.Boxes) * 0.618034f, 1.f));
            Boxes.Add(Box);
            Materials.Add(Mid);
        }
    }
    return true;
}

UDirectionalLightComponent* UAssetStudioVolumeComponent::FindKey(float DeltaTime)
{
    if (KeyLight)
    {
        return Cast<UDirectionalLightComponent>(KeyLight->GetLightComponent());
    }
    Search -= DeltaTime;
    if (Search > 0.f && Found.IsValid() && Found->IsVisible())
    {
        return Found.Get();
    }
    Search = 1.f;
    Found = nullptr;
    for (TActorIterator<ADirectionalLight> It(GetWorld()); It; ++It)
    {
        auto* Light = Cast<UDirectionalLightComponent>(It->GetLightComponent());
        if (!Light || !Light->IsVisible())
        {
            continue;
        }
        const UDirectionalLightComponent* Best = Found.Get();
        if (!Best || (Light->IsUsedAsAtmosphereSunLight() && !Best->IsUsedAsAtmosphereSunLight()) ||
            (Light->IsUsedAsAtmosphereSunLight() == Best->IsUsedAsAtmosphereSunLight() && Light->Intensity > Best->Intensity))
        {
            Found = Light;
        }
    }
    return Found.Get();
}

void UAssetStudioVolumeComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
    Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
    auto* Effect = Cast<AAssetStudioVolumeEffect>(GetOwner());
    const UAssetStudioVolumeClip* Clip = Effect ? Effect->VolumeClip.Get() : nullptr;
    if (!Clip || !Prepare(Clip))
    {
        return;
    }
    TArray<UInstancedStaticMeshComponent*> Cards;
    Effect->GetComponents(Cards);
    if (!bRanked && !Cards.IsEmpty() && Cards.Num() == Clip->Cards.Num())
    {
        // The effect gives card batch i the sort priority i.
        bRanked = true;
        Cards.Sort([](const UInstancedStaticMeshComponent& A, const UInstancedStaticMeshComponent& B)
            { return A.TranslucencySortPriority < B.TranslucencySortPriority; });
        for (int32 i = 0; i < Cards.Num(); ++i)
        {
            Cards[i]->SetTranslucentSortPriority(2 * Clip->Cards[i]);
        }
    }
    // Stop() hides the cards and ends playback. Follow it, and allow paused seeks on volume-only effects.
    bool bShown = !Effect->IsStopped() && (Effect->bPlaying || Clip->Cards.IsEmpty());
    if (!Effect->IsStopped())
    {
        for (const UInstancedStaticMeshComponent* Card : Cards)
        {
            bShown = bShown || Card->IsVisible();
        }
    }

    // Design key (-.54, 1, .68) in UE axes, unless the level has a directional light.
    FVector KeyDirection(-0.68, -0.54, 1.0);
    FLinearColor KeyColor = FLinearColor::White;
    if (const UDirectionalLightComponent* Light = FindKey(DeltaTime))
    {
        KeyDirection = -Light->GetForwardVector();
        KeyColor = Light->GetLightColor();
    }
    const FLinearColor Output(Effect->Tint.R, Effect->Tint.G, Effect->Tint.B,
        FMath::Max(0.f, Effect->Tint.A * Effect->Intensity * Effect->GetCancelAlpha()));
    const float EffectiveQuality = FMath::Clamp(Quality * Effect->GetVolumeQualityScale(), 0.25f, 2.f);
    const int32 Last = Clip->Frames;
    const float T = FMath::Clamp(Effect->Frame, 0.f, float(Last));
    const int32 K0 = FMath::Min(FMath::FloorToInt(T), Last);
    const int32 K1 = FMath::Min(K0 + 1, Last);
    const float A = T - K0;
    const float Radius = FMath::Max(0.01f, Effect->Radius);
    int32 Index = 0;
    for (const FAssetStudioVolumeTrack& Track : Clip->Tracks)
    {
        const float* S = Track.Samples.GetData();
        const int32 Span = 6 + 7 * Track.Boxes;
        const int32 Stride = Track.Groups * Span;
        const int32 Count = Track.Frames.Num();
        for (int32 g = 0; g < Track.Groups; ++g)
        {
            const int32 O0 = K0 * Stride + g * Span;
            const int32 O1 = K1 * Stride + g * Span;
            const float Strength = FMath::Lerp(S[O0 + 1], S[O1 + 1], A);
            float FrameIndex = FMath::Lerp(S[O0], S[O1], A);
            if (!Track.bBurst)
            {
                FrameIndex -= Count * FMath::FloorToFloat(FrameIndex / Count);
            }
            const int32 Lo = FMath::Clamp(FMath::FloorToInt(FrameIndex), 0, Count - 1);
            const int32 Hi = Track.bBurst ? FMath::Min(Lo + 1, Count - 1) : (Lo + 1) % Count;
            const float Steps = S[O0 + 3] > 0.f ? S[O0 + 3] : S[O1 + 3];
            for (int32 b = 0; b < Track.Boxes; ++b, ++Index)
            {
                UStaticMeshComponent* Box = Boxes[Index];
                UMaterialInstanceDynamic* Mid = Materials[Index];
                const float* P0 = S + O0 + 6 + 7 * b;
                const float* P1 = S + O1 + 6 + 7 * b;
                const FVector Size(FMath::Lerp(P0[4], P1[4], A), FMath::Lerp(P0[5], P1[5], A), FMath::Lerp(P0[6], P1[6], A));
                const bool bVisible = bShown && Strength > 0.f && Output.A > 0.f && Size.GetMin() > 1e-5;
                Box->SetVisibility(bVisible);
                if (!bVisible)
                {
                    continue;
                }
                const FVector P(FMath::Lerp(P0[0], P1[0], A), FMath::Lerp(P0[1], P1[1], A), FMath::Lerp(P0[2], P1[2], A));
                const float Yaw = FMath::Lerp(P0[3], P1[3], A);
                // Design +X right, +Y up, +Z towards the viewer -> UE +Y, +Z, -X. The cube
                // is 100 cm, its X spans the design depth, Y the width and Z the height.
                Box->SetRelativeTransform(FTransform(
                    FRotator(0.f, -FMath::RadiansToDegrees(Yaw), 0.f),
                    FVector(-P.Z, P.X, P.Y) * (100.f * Radius),
                    FVector(Size.Z, Size.X, Size.Y) * Radius) *
                    FTransform(Track.PlaceRotation, FVector(0, 0, Track.PlaceLift * 100.f * Radius)));
                Mid->SetTextureParameterValue(TEXT("First"), Track.Frames[Lo]);
                Mid->SetTextureParameterValue(TEXT("Second"), Track.Frames[Hi]);
                Mid->SetScalarParameterValue(TEXT("Fraction"), FrameIndex - Lo);
                Mid->SetScalarParameterValue(TEXT("GasTime"), FrameIndex / Count);
                Mid->SetScalarParameterValue(TEXT("Strength"), Strength);
                Mid->SetScalarParameterValue(TEXT("Amount"), FMath::Lerp(S[O0 + 2], S[O1 + 2], A));
                Mid->SetScalarParameterValue(TEXT("Steps"), Steps * EffectiveQuality);
                Mid->SetScalarParameterValue(TEXT("Ignition"), FMath::Lerp(S[O0 + 4], S[O1 + 4], A));
                Mid->SetScalarParameterValue(TEXT("SmokeCover"), FMath::Lerp(S[O0 + 5], S[O1 + 5], A));
                Mid->SetScalarParameterValue(TEXT("DepthClip"), bDepthClip ? 1.f : 0.f);
                Mid->SetVectorParameterValue(TEXT("KeyDirection"), FLinearColor(KeyDirection.X, KeyDirection.Y, KeyDirection.Z, 0.f));
                Mid->SetVectorParameterValue(TEXT("KeyColor"), KeyColor);
                Mid->SetVectorParameterValue(TEXT("OutputTint"), Output);
            }
        }
    }
}
