#include "AssetStudioSurfaceEffect.h"

#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"

AAssetStudioSurfaceEffect::AAssetStudioSurfaceEffect()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.bStartWithTickEnabled = false;
    SetRootComponent(CreateDefaultSubobject<USceneComponent>(TEXT("Origin")));
}

void AAssetStudioSurfaceEffect::BeginPlay()
{
    Super::BeginPlay();
    if (bAutoPlay)
    {
        Trigger();
    }
}

bool AAssetStudioSurfaceEffect::Prepare()
{
    if (!Clip || Clip->Frames <= 0 || Clip->Layers.IsEmpty())
    {
        return false;
    }
    if (!Parts.IsEmpty())
    {
        return Parts.Num() == Clip->Layers.Num();
    }
    for (const FAssetStudioSurfaceLayer& Layer : Clip->Layers)
    {
        if (!Layer.StaticMesh || !Layer.Material)
        {
            return false;
        }
    }
    for (const FAssetStudioSurfaceLayer& Layer : Clip->Layers)
    {
        auto* Part = NewObject<UStaticMeshComponent>(this, NAME_None, RF_Transient);
        Part->SetupAttachment(GetRootComponent());
        Part->SetMobility(EComponentMobility::Movable);
        Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Part->SetCanEverAffectNavigation(false);
        Part->SetCastShadow(false);
        Part->SetTranslucentSortPriority(Layer.Order);
        Part->SetStaticMesh(Layer.StaticMesh);
        Part->SetVisibility(false);
        Part->RegisterComponent();
        UMaterialInstanceDynamic* Mid = Part->CreateDynamicMaterialInstance(0, Layer.Material);
        if (Mid)
        {
            Mid->SetScalarParameterValue(TEXT("UseNiagaraClock"), 0.f);
        }
        Parts.Add(Part);
        Materials.Add(Mid);
    }
    return true;
}

float AAssetStudioSurfaceEffect::MarchStepsForQuality() const
{
    switch (Quality)
    {
    case EAssetStudioQuality::Low:
        return 14.f;
    case EAssetStudioQuality::Medium:
        return 24.f;
    default:
        return 40.f;
    }
}

void AAssetStudioSurfaceEffect::Play()
{
    Trigger();
}

void AAssetStudioSurfaceEffect::PlayAt(int32 SeedOverride, bool bHasTarget, FVector TargetLocation, FVector TargetNormal)
{
    SeedOverrideValue = SeedOverride;
    if (bHasTarget)
    {
        SetActorLocation(TargetLocation);
        if (!TargetNormal.IsNearlyZero())
        {
            SetActorRotation(FQuat::FindBetweenNormals(FVector::UpVector, TargetNormal.GetSafeNormal()));
        }
    }
    Trigger();
}

void AAssetStudioSurfaceEffect::Trigger()
{
    if (!bDefaultsCaptured)
    {
        DefaultRadius = Radius;
        DefaultIntensity = Intensity;
        bDefaultsCaptured = true;
    }
    if (!Prepare())
    {
        UE_LOG(LogTemp, Warning, TEXT("Missing or invalid AssetStudio surface clip: %s"), *GetName());
        return;
    }
    bStopped = false;
    bCancelling = false;
    CancelElapsed = 0.f;
    CancelAlpha = 1.f;
    CancelCutoffFrame = -1.f;
    bManualHit = false;
    ManualHitFrame = -1.f;
    Frame = 0.f;
    bPlaying = true;
    SetActorTickEnabled(true);
    DrawFrame(0);
}

bool AAssetStudioSurfaceEffect::AttachAndTrigger(USceneComponent* Parent, FName SocketName)
{
    if (!IsValid(Parent) || (!SocketName.IsNone() && !Parent->DoesSocketExist(SocketName)) ||
        !AttachToComponent(Parent, FAttachmentTransformRules::SnapToTargetNotIncludingScale, SocketName))
    {
        return false;
    }
    Trigger();
    return bPlaying;
}

void AAssetStudioSurfaceEffect::TriggerHit(bool bHasImpact, FVector WorldPoint, FVector WorldNormal)
{
    if (bCancelling || bStopped || !Prepare())
    {
        return;
    }
    if (bHasImpact)
    {
        SetActorLocation(WorldPoint);
        if (!WorldNormal.IsNearlyZero())
        {
            SetActorRotation(FQuat::FindBetweenNormals(FVector::UpVector, WorldNormal.GetSafeNormal()));
        }
    }
    if (Clip->EventFrame >= 0 && Frame < float(Clip->EventFrame))
    {
        Frame = float(Clip->EventFrame);
    }
    bManualHit = true;
    ManualHitFrame = Frame;
    DrawFrame(FMath::FloorToInt(Frame));
}

void AAssetStudioSurfaceEffect::Cancel(bool bImmediate)
{
    if (bImmediate || CancelFadeDuration <= 0.f)
    {
        Stop();
        return;
    }
    if (bStopped)
    {
        return;
    }
    if (!bCancelling)
    {
        bCancelling = true;
        CancelElapsed = 0.f;
        CancelAlpha = 1.f;
        CancelCutoffFrame = Frame;
    }
    SetActorTickEnabled(true);
    if (DrawnFrame != INDEX_NONE && Prepare())
    {
        DrawFrame(DrawnFrame);
    }
}

void AAssetStudioSurfaceEffect::Stop()
{
    bPlaying = false;
    bStopped = true;
    bCancelling = false;
    CancelAlpha = 0.f;
    DrawnFrame = INDEX_NONE;
    SetActorTickEnabled(false);
    for (UStaticMeshComponent* Part : Parts)
    {
        if (Part)
        {
            Part->SetVisibility(false);
        }
    }
}

void AAssetStudioSurfaceEffect::SetQuality(EAssetStudioQuality Tier)
{
    Quality = Tier;
    if (!bStopped && DrawnFrame != INDEX_NONE && Prepare())
    {
        DrawFrame(DrawnFrame);
    }
}

void AAssetStudioSurfaceEffect::ResetForPool()
{
    if (!bDefaultsCaptured)
    {
        DefaultRadius = Radius;
        DefaultIntensity = Intensity;
        bDefaultsCaptured = true;
    }
    Stop();
    Frame = 0.f;
    CancelElapsed = 0.f;
    CancelAlpha = 1.f;
    CancelCutoffFrame = -1.f;
    bManualHit = false;
    ManualHitFrame = -1.f;
    SeedOverrideValue = -1;
    Tint = FLinearColor::White;
    Intensity = DefaultIntensity;
    Speed = 1.f;
    Duration = 0.f;
    Radius = DefaultRadius;
    Quality = EAssetStudioQuality::High;
}

void AAssetStudioSurfaceEffect::SeekFrame(float SampleFrame)
{
    bStopped = false;
    SetPlaybackFrame(SampleFrame);
}

void AAssetStudioSurfaceEffect::SetPlaybackFrame(float SampleFrame)
{
    if (!Prepare())
    {
        return;
    }
    Frame = FMath::Max(0.f, SampleFrame);
    if (Frame >= Clip->Frames)
    {
        if (!Clip->bLoop || bCancelling)
        {
            Frame = Clip->Frames;
            Stop();
            return;
        }
        Frame = FMath::Fmod(Frame, float(Clip->Frames));
    }
    DrawFrame(FMath::FloorToInt(Frame));
}

void AAssetStudioSurfaceEffect::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);
    if (bCancelling)
    {
        CancelElapsed += DeltaSeconds;
        CancelAlpha = CancelFadeDuration > 0.f ? FMath::Clamp(1.f - CancelElapsed / CancelFadeDuration, 0.f, 1.f) : 0.f;
        if (CancelAlpha <= 0.f)
        {
            Stop();
            return;
        }
    }
    if (bPlaying && Clip)
    {
        const float Rate = Duration > 0.f ? Clip->Frames / Duration : 30.f;
        SetPlaybackFrame(Frame + DeltaSeconds * FMath::Max(Speed, 0.f) * Rate);
    }
    else if (bCancelling && Clip && DrawnFrame != INDEX_NONE && Prepare())
    {
        DrawFrame(DrawnFrame);
    }
}

void AAssetStudioSurfaceEffect::DrawFrame(int32 SampleIndex)
{
    if (!Clip || Clip->Frames <= 0)
    {
        return;
    }
    const int32 F = Clip->bLoop ? ((SampleIndex % Clip->Frames) + Clip->Frames) % Clip->Frames : SampleIndex;
    DrawnFrame = F;
    float Burst = 0.f;
    if (Clip->EventFrame >= 0)
    {
        const int32 Offset = F - Clip->EventFrame;
        Burst = (Offset == 0 || Offset == 1) ? 1.f : 0.19f * FMath::Exp(-FMath::Abs(float(Offset)) * 0.32f);
    }
    if (bManualHit)
    {
        const float HitOffset = float(F) - ManualHitFrame;
        const float ManualBurst = (HitOffset >= 0.f && HitOffset <= 1.5f)
            ? 1.f
            : 0.19f * FMath::Exp(-FMath::Abs(HitOffset) * 0.32f);
        Burst = FMath::Max(Burst, ManualBurst);
    }

    int32 MinPresentTier = 2;
    for (const FAssetStudioSurfaceLayer& Layer : Clip->Layers)
    {
        MinPresentTier = FMath::Min(MinPresentTier, Layer.LodTier);
    }
    const int32 AllowedTier = FMath::Max(MinPresentTier, int32(Quality));
    const float EffectiveRadius = FMath::Max(0.01f, Radius);
    const float EffectiveLife = FMath::Max(0.f, Intensity);
    const float MarchSteps = MarchStepsForQuality();
    const FLinearColor EffectiveTint(Tint.R, Tint.G, Tint.B, FMath::Clamp(Tint.A * CancelAlpha, 0.f, 1.f));
    const float Phase = float(F) / float(Clip->Frames);
    const float TimeSec = float(F) / 30.f;

    for (int32 i = 0; i < Parts.Num(); ++i)
    {
        const FAssetStudioSurfaceLayer& Layer = Clip->Layers[i];
        UStaticMeshComponent* Part = Parts[i];
        UMaterialInstanceDynamic* Mid = Materials[i];
        const bool bLockedOut = bCancelling && float(Layer.StartFrame) > CancelCutoffFrame;
        const bool bVisible = !bStopped
            && !bLockedOut
            && EffectiveTint.A > 0.f
            && F >= Layer.StartFrame
            && F <= Layer.EndFrame
            && Layer.LodTier <= AllowedTier;
        Part->SetVisibility(bVisible);
        if (!bVisible || !Mid)
        {
            continue;
        }
        Mid->SetVectorParameterValue(TEXT("Anim"), FLinearColor(float(F - Layer.StartFrame), EffectiveLife, Phase, TimeSec));
        Mid->SetVectorParameterValue(TEXT("State"), FLinearColor(Burst, Clip->bLoop ? 1.f : 0.f, Layer.Luminous, float(Layer.Rig)));
        Mid->SetVectorParameterValue(TEXT("Tint"), EffectiveTint);
        Mid->SetScalarParameterValue(TEXT("Radius"), EffectiveRadius);
        Mid->SetScalarParameterValue(TEXT("MarchSteps"), MarchSteps);
        Mid->SetScalarParameterValue(TEXT("UseNiagaraClock"), 0.f);
    }
}
