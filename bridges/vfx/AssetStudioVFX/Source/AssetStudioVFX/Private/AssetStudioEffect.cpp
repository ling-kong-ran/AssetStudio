#include "AssetStudioEffect.h"

#include "Camera/PlayerCameraManager.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/World.h"
#include "Kismet/GameplayStatics.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Modules/ModuleManager.h"
#include "ProceduralMeshComponent.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, AssetStudioVFX)

AAssetStudioEffect::AAssetStudioEffect()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.bStartWithTickEnabled = false;
    SetRootComponent(CreateDefaultSubobject<USceneComponent>(TEXT("Origin")));
}

void AAssetStudioEffect::BeginPlay()
{
    Super::BeginPlay();
    if (bAutoPlay)
    {
        Trigger();
    }
}

bool AAssetStudioEffect::Prepare()
{
    if (!Clip || !Clip->Quad || Clip->Frames <= 0 || Clip->Layers.IsEmpty())
    {
        return false;
    }
    if (!Batches.IsEmpty())
    {
        return Batches.Num() == Clip->Layers.Num();
    }
    for (const FAssetStudioLayer& Layer : Clip->Layers)
    {
        if (!Layer.Material || Layer.Count <= 0 ||
            Layer.Samples.Num() != (int64(Clip->Frames) + 1) * Layer.Count * 6 ||
            (!Layer.Landing.IsEmpty() && Layer.Landing.Num() != Layer.Count * 3 &&
             Layer.Landing.Num() != Layer.Samples.Num() / 2))
        {
            return false;
        }
    }

    auto MakeBatch = [this](int32 Order)
    {
        auto* Batch = NewObject<UInstancedStaticMeshComponent>(this, NAME_None, RF_Transient);
        Batch->SetupAttachment(GetRootComponent());
        Batch->SetMobility(EComponentMobility::Movable);
        Batch->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Batch->SetCanEverAffectNavigation(false);
        Batch->SetCastShadow(false);
        Batch->SetTranslucentSortPriority(Order);
        Batch->SetStaticMesh(Clip->Quad);
        // Per instance: shell fade, end-on amount (read by the layer material).
        Batch->SetNumCustomDataFloats(2);
        Batch->RegisterComponent();
        return Batch;
    };
    bFaceLayer = false;
    for (const FAssetStudioLayer& Layer : Clip->Layers)
    {
        const int32 Order = Batches.Num();
        auto* Batch = MakeBatch(Order);
        Batches.Add(Batch);
        Materials.Add(Batch->CreateDynamicMaterialInstance(0, Layer.Material));
        bFaceLayer |= Layer.Facing > 0 || !Layer.Path.IsEmpty();
        UInstancedStaticMeshComponent* Glow = nullptr;
        UMaterialInstanceDynamic* GlowMaterial = nullptr;
        if (Layer.bShells && Layer.GlowMaterial)
        {
            Glow = MakeBatch(Order);
            GlowMaterial = Glow->CreateDynamicMaterialInstance(0, Layer.GlowMaterial);
        }
        Glows.Add(Glow);
        GlowMaterials.Add(GlowMaterial);
        UProceduralMeshComponent* Ribbon = nullptr;
        UMaterialInstanceDynamic* RibbonMaterial = nullptr;
        if (!Layer.Path.IsEmpty() && Layer.RibbonMaterial)
        {
            Ribbon = NewObject<UProceduralMeshComponent>(this, NAME_None, RF_Transient);
            Ribbon->SetupAttachment(GetRootComponent());
            Ribbon->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            Ribbon->SetCanEverAffectNavigation(false);
            Ribbon->SetCastShadow(false);
            Ribbon->SetTranslucentSortPriority(Order);
            Ribbon->bUseAsyncCooking = true;
            Ribbon->RegisterComponent();
            RibbonMaterial = UMaterialInstanceDynamic::Create(Layer.RibbonMaterial, this);
        }
        Ribbons.Add(Ribbon);
        RibbonMaterials.Add(RibbonMaterial);
    }
    for (int32 j = 0; j < Clip->Layers.Num(); ++j)
    {
        const FAssetStudioLayer& Layer = Clip->Layers[j];
        UMaterialInstanceDynamic* ArtMaterial =
            !Layer.Art.IsEmpty() && Layer.ArtMaterial ? UMaterialInstanceDynamic::Create(Layer.ArtMaterial, this) : nullptr;
        ArtMaterials.Add(ArtMaterial);
        if (!ArtMaterial)
        {
            continue;
        }
        for (int32 p = 0; p < Layer.Art.Num(); ++p)
        {
            const FAssetStudioArtPass& Pass = Layer.Art[p];
            const int32 N = Pass.Vertices.Num() / 3;
            if (N < 3 || Pass.Colors.Num() != N * 4 || Pass.Pieces <= 0 ||
                Pass.Transforms.Num() != (int64(Clip->Frames) + 1) * Pass.Pieces * 10)
            {
                continue;
            }
            TArray<FVector> Vertices;
            TArray<FLinearColor> Colors;
            TArray<int32> Triangles;
            Vertices.Reserve(N);
            Colors.Reserve(N);
            for (int32 i = 0; i < N; ++i)
            {
                const float* V = Pass.Vertices.GetData() + i * 3;
                // Design +X right, +Y up, +Z towards viewer -> UE +Y, +Z, -X (cm per radius).
                Vertices.Add(FVector(-V[2], V[0], V[1]) * 100.0);
                const float* K = Pass.Colors.GetData() + i * 4;
                Colors.Emplace(K[0], K[1], K[2], K[3]);
            }
            // The axis change mirrors: reverse each triangle to keep its front face.
            for (int32 t = 0; t + 2 < N; t += 3)
            {
                Triangles.Append({t, t + 2, t + 1});
            }
            ArtViews.Add({j, p, ArtPieces.Num()});
            for (int32 k = 0; k < Pass.Pieces; ++k)
            {
                auto* Piece = NewObject<UProceduralMeshComponent>(this, NAME_None, RF_Transient);
                Piece->SetupAttachment(GetRootComponent());
                Piece->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                Piece->SetCanEverAffectNavigation(false);
                Piece->SetCastShadow(false);
                // Same slot as the layer's quads (an aura is not drawn first here).
                Piece->SetTranslucentSortPriority(j);
                Piece->CreateMeshSection_LinearColor(0, Vertices, Triangles, TArray<FVector>(), TArray<FVector2D>(),
                                                     Colors, TArray<FProcMeshTangent>(), false);
                Piece->SetMaterial(0, ArtMaterial);
                Piece->RegisterComponent();
                ArtPieces.Add(Piece);
            }
        }
    }
    return true;
}

void AAssetStudioEffect::DrawArt(int32 Index)
{
    const float Metres = FMath::Max(0.01f, Radius);
    for (const FArtView& Entry : ArtViews)
    {
        const FAssetStudioLayer& Layer = Clip->Layers[Entry.Layer];
        const FAssetStudioArtPass& Pass = Layer.Art[Entry.Pass];
        const bool bLockedOut = bCancelling && LayerActiveAtCancel.IsValidIndex(Entry.Layer) && !LayerActiveAtCancel[Entry.Layer];
        const float Alpha = Layer.Alpha.IsValidIndex(Index) ? Layer.Alpha[Index] : 1.f;
        const float Opacity = (bStopped || bLockedOut) ? 0.f : FMath::Clamp(Alpha * Intensity * Tint.A * CancelAlpha, 0.f, 1.f);
        UMaterialInstanceDynamic* Material = ArtMaterials[Entry.Layer];
        Material->SetVectorParameterValue(TEXT("Tint"), Tint);
        Material->SetScalarParameterValue(TEXT("Opacity"), Opacity);
        for (int32 k = 0; k < Pass.Pieces; ++k)
        {
            UProceduralMeshComponent* Piece = ArtPieces[Entry.First + k];
            Piece->SetVisibility(Opacity > 0.f);
            if (Opacity <= 0.f)
            {
                continue;
            }
            const float* T = Pass.Transforms.GetData() + (int64(Index) * Pass.Pieces + k) * 10;
            // Design axes (x, y, z) -> UE (-z, x, y) is a reflection: a rotation's
            // quaternion (x, y, z, w) becomes (z, -x, -y, w) and the scale axes follow.
            const FQuat Rotation = FQuat(T[5], -T[3], -T[4], T[6]).GetNormalized();
            const FVector Scale = FVector(T[9], T[7], T[8]).ComponentMax(FVector(0.00001)) * Metres;
            const FTransform Place(Layer.PlaceRotation, FVector(0, 0, Layer.PlaceLift * 100.0 * Metres));
            Piece->SetRelativeTransform(FTransform(Rotation, FVector(-T[2], T[0], T[1]) * (100.0 * Metres), Scale) * Place);
        }
    }
}

// The first player's camera in actor space. Camera-facing forms follow it every tick.
bool AAssetStudioEffect::ViewPoint(FVector& Out)
{
    const APlayerCameraManager* Camera = UGameplayStatics::GetPlayerCameraManager(this, 0);
    if (!Camera)
    {
        return false;
    }
    const FTransform& Actor = GetActorTransform();
    Out = Actor.InverseTransformPosition(Camera->GetCameraLocation());
    const FRotationMatrix Axes(Camera->GetCameraRotation());
    ViewRight =
        Actor.InverseTransformVectorNoScale(Axes.GetScaledAxis(EAxis::Y)).GetSafeNormal();
    ViewUp =
        Actor.InverseTransformVectorNoScale(Axes.GetScaledAxis(EAxis::Z)).GetSafeNormal();
    return true;
}

// Turn about the layer's vertical axis so its front (design +Z, UE -X) faces the camera.
FVector AAssetStudioEffect::Turn(const FVector& V) const
{
    const double Ex = View.Y, Ez = -View.X;
    const double Len = FMath::Sqrt(Ex * Ex + Ez * Ez);
    if (!bHasView || Len < 1e-4)
    {
        return V;
    }
    const double S = Ex / Len, C = Ez / Len;
    const double X = V.Y, Z = -V.X;
    const double X2 = C * X + S * Z, Z2 = -S * X + C * Z;
    return FVector(-Z2, X2, V.Z);
}

// Camera-facing quads, as src/vfxFlow.ts: a sprite keeps its in-plane angle; an axial
// quad turns about its long axis and shows its round section when seen end-on.
void AAssetStudioEffect::Face(const FAssetStudioLayer& Layer, FTransform& Pose, float Yaw, float& EndOn) const
{
    EndOn = 0.f;
    if (!bHasView || Layer.Facing <= 0)
    {
        return;
    }
    const FQuat Rotation = Pose.GetRotation();
    const FVector Scale = Pose.GetScale3D();
    FVector Center = Pose.GetTranslation();
    FVector Right = Rotation.GetAxisX() * Scale.X * 100.0;
    FVector Top = -Rotation.GetAxisY() * Scale.Y * 100.0;
    if (Layer.bFace)
    {
        Center = Turn(Center);
        Right = Turn(Right);
        Top = Turn(Top);
    }
    const FVector ToCamera = (View - Center).GetSafeNormal();
    const double Width = Right.Size();
    FVector U, V;
    double Span = Top.Size();
    if (Layer.Facing >= 2)
    {
        const double C = FMath::Cos(Yaw), S = FMath::Sin(Yaw);
        U = ViewRight * C + ViewUp * S;
        V = ViewUp * C - ViewRight * S;
    }
    else
    {
        const double Shaft = FMath::Max(Span, 1e-4);
        const FVector Across = Top - ToCamera * FVector::DotProduct(Top, ToCamera);
        const double Fraction = Across.Size() / Shaft;
        V = Across.Size() > 1e-4 ? Across.GetSafeNormal() : ViewUp;
        U = FVector::CrossProduct(V, ToCamera).GetSafeNormal();
        Span = FMath::Lerp(Width, Shaft, Fraction);
        const double Elongated = FMath::Clamp((Shaft / FMath::Max(Width, 1e-4) - 1.5) / 1.5, 0.0, 1.0);
        EndOn = Elongated * (1.0 - FMath::SmoothStep(0.15, 0.6, Fraction));
    }
    Pose.SetRotation(FRotationMatrix::MakeFromXY(U, -V).ToQuat());
    Pose.SetScale3D(FVector(Width / 100.0, Span / 100.0, 1.0));
    Pose.SetTranslation(Center);
}

// Bolt and slash polylines from the clip, or a trail rebuilt from the sampled path,
// widened across the view direction (caps grow along the on-screen tangent end-on).
void AAssetStudioEffect::DrawRibbon(int32 j, int32 Index)
{
    const FAssetStudioLayer& Layer = Clip->Layers[j];
    UProceduralMeshComponent* Ribbon = Ribbons[j];
    const double Cm = 100.0 * FMath::Max(0.01f, Radius);
    TArray<TArray<FVector4>> Lines;
    if (!Layer.Runs.IsEmpty())
    {
        int32 Run = 0, Point = 0;
        for (int32 f = 0; f < Index && f < Layer.FrameRuns.Num(); ++f)
        {
            for (int32 r = 0; r < Layer.FrameRuns[f]; ++r)
            {
                Point += Layer.Runs[Run++];
            }
        }
        const int32 Count = Layer.FrameRuns.IsValidIndex(Index) ? Layer.FrameRuns[Index] : 0;
        for (int32 r = 0; r < Count && Layer.Runs.IsValidIndex(Run); ++r, ++Run)
        {
            TArray<FVector4>& Line = Lines.AddDefaulted_GetRef();
            for (int32 q = 0; q < Layer.Runs[Run]; ++q, ++Point)
            {
                const float* L = Layer.Lines.GetData() + Point * 4;
                Line.Emplace(L[0], L[1], L[2], L[3]);
            }
        }
    }
    else
    {
        const int32 J = Clip->bLoop && Index == Clip->Frames ? 0 : Index;
        for (int32 i = 0; i < Layer.Count; ++i)
        {
            const float* P = Layer.Samples.GetData() + (Index * Layer.Count + i) * 6;
            const float W = P[4], H = P[5];
            if (!(W > 0.00001f && H > 0.00001f))
            {
                continue;
            }
            TArray<FVector4>& Line = Lines.AddDefaulted_GetRef();
            TArray<double> Along = {0.0};
            Line.Emplace(P[0], P[1], P[2], 0.f);
            double Total = 0.0;
            for (int32 Back = 1; Back <= Clip->TrailFrames && Total < H; ++Back)
            {
                const int32 B = Clip->bLoop ? ((J - Back) % Clip->Frames + Clip->Frames) % Clip->Frames
                                            : FMath::Max(0, J - Back);
                const float* O = Layer.Samples.GetData() + (B * Layer.Count + i) * 6;
                const FVector A(Line.Last().X, Line.Last().Y, Line.Last().Z);
                FVector Next(O[0], O[1], O[2]);
                const double D = FVector::Dist(A, Next);
                if (D > Clip->TrailGap)
                {
                    break;
                }
                if (Total + D > H)
                {
                    Next = FMath::Lerp(A, Next, (H - Total) / D);
                }
                Total += FMath::Min(D, H - Total);
                Line.Emplace(Next.X, Next.Y, Next.Z, 0.f);
                Along.Add(Total);
            }
            for (int32 q = 0; q < Line.Num(); ++q)
            {
                Line[q].W = W * (1.0 - 0.8 * (Total > 0 ? Along[q] / Total : 0.0)) / 2.0;
            }
        }
    }
    TArray<FVector> Vertices, Normals;
    TArray<FVector2D> UV;
    TArray<int32> Triangles;
    TArray<FLinearColor> Colors;
    TArray<FProcMeshTangent> Tangents;
    for (const TArray<FVector4>& Line : Lines)
    {
        const int32 N = Line.Num();
        if (N < 1)
        {
            continue;
        }
        // Design +X right, +Y up, +Z towards viewer -> UE +Y, +Z, -X.
        auto Point = [&](int32 q)
        {
            const FVector P = FVector(-Line[q].Z, Line[q].X, Line[q].Y) * Cm;
            return Layer.bFace ? Turn(P) : P;
        };
        const int32 First = Vertices.Num();
        for (int32 k = -1; k <= N; ++k)
        {
            const int32 At = FMath::Clamp(k, 0, N - 1);
            const FVector P = Point(At);
            FVector T = Point(FMath::Max(0, At - 1)) - Point(FMath::Min(N - 1, At + 1));
            T = T.Size() > 1e-6 ? T.GetSafeNormal() : FVector::UpVector;
            const FVector ToCamera = bHasView ? (View - P).GetSafeNormal() : -ViewRight ^ ViewUp;
            FVector Across = FVector::CrossProduct(T, ToCamera);
            Across = Across.Size() > 1e-4 ? Across.GetSafeNormal() : ViewRight;
            FVector Screen = T - ToCamera * FVector::DotProduct(T, ToCamera);
            const double Sl = Screen.Size();
            Screen = Sl > 1e-4 ? Screen / Sl : FVector::CrossProduct(Across, ToCamera);
            const double EndOn = 1.0 - FMath::SmoothStep(0.15, 0.6, Sl);
            const double Cap = k < 0 ? 1.0 : (k >= N ? -1.0 : 0.0);
            const double Half = Line[At].W * Cm;
            const double Head = N == 1 || k < 0 || k >= N ? 0.5 : 1.0 - double(At) / (N - 1);
            for (int32 Side = 0; Side < 2; ++Side)
            {
                Vertices.Add(P + Across * (Side * 2 - 1) * Half + Screen * Cap * Half * EndOn);
                Normals.Add(ToCamera);
                // The strip picture has the head (v = 1 in the workshop) on its top row.
                UV.Emplace(Side, 1.0 - Head);
            }
        }
        for (int32 k = 0; k < N + 1; ++k)
        {
            const int32 A = First + 2 * k;
            Triangles.Append({A, A + 1, A + 2, A + 1, A + 3, A + 2});
        }
    }
    Ribbon->ClearMeshSection(0);
    if (!Triangles.IsEmpty())
    {
        Ribbon->CreateMeshSection_LinearColor(0, Vertices, Triangles, Normals, UV, Colors, Tangents, false);
        Ribbon->SetMaterial(0, RibbonMaterials[j]);
    }
}

float AAssetStudioEffect::GetVolumeQualityScale() const
{
    switch (Quality)
    {
    case EAssetStudioQuality::Low:
        return 0.4f;
    case EAssetStudioQuality::Medium:
        return 0.65f;
    default:
        return 1.f;
    }
}

void AAssetStudioEffect::Play()
{
    Trigger();
}

void AAssetStudioEffect::PlayAt(int32 SeedOverride, bool bHasTarget, FVector TargetLocation, FVector TargetNormal)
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

void AAssetStudioEffect::Trigger()
{
    if (!bDefaultsCaptured)
    {
        DefaultRadius = Radius;
        DefaultIntensity = Intensity;
        bDefaultsCaptured = true;
    }
    if (!Prepare())
    {
        UE_LOG(LogTemp, Warning, TEXT("Missing or invalid AssetStudio clip: %s"), *GetName());
        return;
    }
    bStopped = false;
    bCancelling = false;
    CancelElapsed = 0.f;
    CancelAlpha = 1.f;
    CancelCutoffFrame = -1.f;
    LayerActiveAtCancel.Reset();
    bManualHit = false;
    ManualHitFrame = -1.f;
    bHasManualHitPoint = false;
    Frame = 0.f;
    bPlaying = true;
    SetActorTickEnabled(true);
    RainFrame = INDEX_NONE;
    DrawFrame(0);
}

bool AAssetStudioEffect::AttachAndTrigger(USceneComponent* Parent, FName SocketName)
{
    if (!IsValid(Parent) || (!SocketName.IsNone() && !Parent->DoesSocketExist(SocketName)) ||
        !AttachToComponent(Parent, FAttachmentTransformRules::SnapToTargetNotIncludingScale, SocketName))
    {
        return false;
    }
    Trigger();
    return bPlaying;
}

void AAssetStudioEffect::TriggerHit(bool bHasImpact, FVector WorldPoint, FVector WorldNormal)
{
    if (bCancelling || bStopped || !Prepare())
    {
        return;
    }
    if (Clip->EventFrame >= 0 && Frame < float(Clip->EventFrame))
    {
        Frame = float(Clip->EventFrame);
    }
    bManualHit = true;
    ManualHitFrame = Frame;
    bHasManualHitPoint = bHasImpact;
    if (bHasImpact)
    {
        const FTransform& Actor = GetActorTransform();
        ManualHitPoint = Actor.InverseTransformPosition(WorldPoint);
        ManualHitNormal = Actor.InverseTransformVectorNoScale(WorldNormal).GetSafeNormal();
        if (ManualHitNormal.IsNearlyZero())
        {
            ManualHitNormal = FVector::UpVector;
        }
    }
    else
    {
        ManualHitPoint = FVector::ZeroVector;
        ManualHitNormal = FVector::UpVector;
    }
    DrawFrame(FMath::FloorToInt(Frame));
}

void AAssetStudioEffect::Cancel(bool bImmediate)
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
        LayerActiveAtCancel.Reset();
        if (Clip)
        {
            const int32 SampleIdx = FMath::Clamp(FMath::FloorToInt(Frame), 0, Clip->Frames);
            LayerActiveAtCancel.Reserve(Clip->Layers.Num());
            for (const FAssetStudioLayer& Layer : Clip->Layers)
            {
                const float A = Layer.Alpha.IsValidIndex(SampleIdx) ? Layer.Alpha[SampleIdx] : 1.f;
                LayerActiveAtCancel.Add(A > 0.001f);
            }
        }
    }
    SetActorTickEnabled(true);
    if (DrawnFrame != INDEX_NONE && Prepare())
    {
        DrawFrame(DrawnFrame);
    }
}

void AAssetStudioEffect::Stop()
{
    bPlaying = false;
    bStopped = true;
    bCancelling = false;
    CancelAlpha = 0.f;
    DrawnFrame = INDEX_NONE;
    SetActorTickEnabled(false);
    for (UInstancedStaticMeshComponent* Batch : Batches)
    {
        if (Batch)
        {
            Batch->SetVisibility(false);
        }
    }
    for (UInstancedStaticMeshComponent* Glow : Glows)
    {
        if (Glow)
        {
            Glow->SetVisibility(false);
        }
    }
    for (UProceduralMeshComponent* Ribbon : Ribbons)
    {
        if (Ribbon)
        {
            Ribbon->SetVisibility(false);
        }
    }
    for (UProceduralMeshComponent* Piece : ArtPieces)
    {
        if (Piece)
        {
            Piece->SetVisibility(false);
        }
    }
}

void AAssetStudioEffect::SetQuality(EAssetStudioQuality Tier)
{
    Quality = Tier;
    if (!bStopped && DrawnFrame != INDEX_NONE && Prepare())
    {
        DrawFrame(DrawnFrame);
    }
}

void AAssetStudioEffect::ResetForPool()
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
    LayerActiveAtCancel.Reset();
    bManualHit = false;
    ManualHitFrame = -1.f;
    bHasManualHitPoint = false;
    ManualHitPoint = FVector::ZeroVector;
    ManualHitNormal = FVector::UpVector;
    SeedOverrideValue = -1;
    RainContacts.Reset();
    RainFrame = INDEX_NONE;
    RainAge = 0.f;
    RainTraceCount = 0;
    for (UInstancedStaticMeshComponent* Batch : Batches)
    {
        if (Batch)
        {
            Batch->ClearInstances();
        }
    }
    for (UInstancedStaticMeshComponent* Glow : Glows)
    {
        if (Glow)
        {
            Glow->ClearInstances();
        }
    }
    for (UProceduralMeshComponent* Ribbon : Ribbons)
    {
        if (Ribbon)
        {
            Ribbon->ClearMeshSection(0);
        }
    }
    Tint = FLinearColor::White;
    Intensity = DefaultIntensity;
    Speed = 1.f;
    Duration = 0.f;
    Radius = DefaultRadius;
    Quality = EAssetStudioQuality::High;
}

void AAssetStudioEffect::Tick(float DeltaSeconds)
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
        RainAge += DeltaSeconds;
        SetPlaybackFrame(Frame + DeltaSeconds * FMath::Max(Speed, 0.f) * Rate);
    }
    else if (bCancelling && Clip && DrawnFrame != INDEX_NONE && Prepare())
    {
        DrawFrame(DrawnFrame);
    }
    else if (bFaceLayer && Clip && DrawnFrame != INDEX_NONE && Prepare())
    {
        // Paused on a frame: camera-facing forms still follow the camera.
        DrawFrame(DrawnFrame);
    }
}

void AAssetStudioEffect::SeekFrame(float SampleFrame)
{
    // Scrubbing always uses the current scene, including a repeated seek after moving a roof.
    bStopped = false;
    RainFrame = INDEX_NONE;
    SetPlaybackFrame(SampleFrame);
}

void AAssetStudioEffect::SetPlaybackFrame(float SampleFrame)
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

void AAssetStudioEffect::ApplyRain(const FAssetStudioLayer& Layer, int32 Sample, FTransform& Pose)
{
    const float* End = Layer.Landing.GetData() + Sample * 3;
    const FVector Ground(-End[2], End[0], End[1]);
    // Match the wind and release height in vfx_motion.pose. Trace in world cm.
    const FVector Start(Ground.X, Ground.Y + 0.17, 1.75);
    if (Ground.Z >= Start.Z)
    {
        return;
    }
    FRainContact* Contact = RainContacts.Find(Ground);
    if (!Contact)
    {
        // Keep misses too. Paired tracks and repeated ticks in a sample share this query.
        Contact = &RainContacts.Add(Ground);
        FHitResult Hit;
        ++RainTraceCount;
        if (GetWorld()->LineTraceSingleByChannel(Hit, RainTransform.TransformPosition(Start),
                RainTransform.TransformPosition(Ground), RainTraceChannel,
                FCollisionQueryParams(SCENE_QUERY_STAT(AssetStudioRain), false, this))
            && !Hit.bStartPenetrating)
        {
            Contact->Point = RainTransform.InverseTransformPosition(Hit.ImpactPoint);
            // A world normal maps back to local by the transpose, including actor scale.
            Contact->Normal = (RainTransform.InverseTransformVectorNoScale(Hit.ImpactNormal)
                * RainTransform.GetScale3D()).GetSafeNormal();
        }
    }
    if (Contact->Normal.IsNearlyZero() || Contact->Point.Z <= Ground.Z + 0.00001)
    {
        return;
    }
    const FVector& N = Contact->Normal;
    const double Cm = Radius * 100.0;
    if (Layer.bSplash)
    {
        Pose.SetTranslation((Contact->Point + N * 0.004) * Cm);
        Pose.SetRotation(FQuat::FindBetweenNormals(FVector::UpVector, N) * Pose.GetRotation());
        return;
    }

    // Preserve phase so a shorter descent still finishes exactly at the authored ripple.
    const double Phase = FMath::Clamp((Start.Z + Layer.Lift - Pose.GetTranslation().Z / Cm)
        / (Start.Z - Ground.Z), 0.0, 1.0);
    FVector Center = FMath::Lerp(Start, Contact->Point, Phase);
    Center.Z += Layer.Lift;
    Pose.SetTranslation(Center * Cm);

    // Clip both bottom corners of the 100 cm plane against the tangent plane.
    FVector Size = Pose.GetScale3D();
    const double Width = FMath::Abs(N.Dot(Pose.GetRotation().GetAxisX()));
    const double Length = FMath::Abs(N.Dot(Pose.GetRotation().GetAxisY()));
    const double Limit = 2.0 * Radius * FMath::Max(0.0, N.Dot(Center - Contact->Point));
    Size.X = FMath::Min(Size.X, Limit / FMath::Max(Width, UE_DOUBLE_SMALL_NUMBER));
    Size.Y = FMath::Min(Size.Y, FMath::Max(0.0, Limit - Size.X * Width)
        / FMath::Max(Length, UE_DOUBLE_SMALL_NUMBER));
    Pose.SetScale3D(Size);
}

void AAssetStudioEffect::DrawFrame(int32 Index)
{
    const float Metres = FMath::Max(0.01f, Radius);
    DrawnFrame = Index;
    bHasView = ViewPoint(View);
    RainTraceCount = 0;
    if (!RainContacts.IsEmpty() && (!bSceneContacts || RainFrame != Index ||
        RainAge >= 1.f / 30.f || CachedChannel != RainTraceChannel ||
        !RainTransform.Equals(GetActorTransform().GetScaled(Metres * 100.0))))
    {
        RainContacts.Reset();
    }
    // Camera in actor space; each layer sees it in its own placed space.
    const FVector ActorView = View, ActorRight = ViewRight, ActorUp = ViewUp;
    bool bHasPrimaryLayer = false;
    for (const FAssetStudioLayer& Candidate : Clip->Layers)
    {
        if (!Candidate.bSecondary)
        {
            bHasPrimaryLayer = true;
            break;
        }
    }
    for (int32 j = 0; j < Batches.Num(); ++j)
    {
        auto* Batch = Batches[j].Get();
        auto* Material = Materials[j].Get();
        const FAssetStudioLayer& Layer = Clip->Layers[j];
        const FTransform Place(Layer.PlaceRotation, FVector(0, 0, Layer.PlaceLift * 100.0 * Metres));
        View = Place.InverseTransformPosition(ActorView);
        ViewRight = Place.InverseTransformVectorNoScale(ActorRight);
        ViewUp = Place.InverseTransformVectorNoScale(ActorUp);
        Batch->SetRelativeTransform(Place);
        if (Glows[j])
        {
            Glows[j]->SetRelativeTransform(Place);
        }
        if (Ribbons[j])
        {
            Ribbons[j]->SetRelativeTransform(Place);
        }
        const bool bCulledByLod = Quality == EAssetStudioQuality::Low && Layer.bSecondary && bHasPrimaryLayer;
        const bool bLockedOut = bCancelling && LayerActiveAtCancel.IsValidIndex(j) && !LayerActiveAtCancel[j];
        const bool bHaltedByHit = bManualHit && !Layer.FollowStream.IsEmpty();
        float HitFade = 1.f;
        if (bManualHit && Layer.ImpactResponse == TEXT("burst"))
        {
            const float HitAge = FMath::Max(0.f, Frame - ManualHitFrame);
            HitFade = HitAge >= 13.f ? 0.f : FMath::Pow(FMath::Max(0.f, 1.f - HitAge / 13.f), 1.6f);
        }
        const float Alpha = Layer.Alpha.IsValidIndex(Index) ? Layer.Alpha[Index] : 1.f;
        const float Opacity = (bStopped || bCulledByLod || bLockedOut || bHaltedByHit)
            ? 0.f
            : FMath::Clamp(Alpha * Intensity * Tint.A * CancelAlpha * HitFade, 0.f, 1.f);
        UInstancedStaticMeshComponent* Glow = Glows[j];
        UProceduralMeshComponent* Ribbon = Ribbons[j];
        const bool bRibbon = Ribbon != nullptr && Layer.bQuads;
        Batch->SetVisibility(Opacity > 0.f && !bRibbon && Layer.bQuads);
        if (Glow)
        {
            Glow->SetVisibility(Opacity > 0.f);
        }
        if (Ribbon)
        {
            Ribbon->SetVisibility(Opacity > 0.f && Layer.bQuads);
        }
        if (Opacity <= 0.f)
        {
            continue;
        }
        Material->SetVectorParameterValue(TEXT("Tint"), Tint);
        Material->SetScalarParameterValue(TEXT("Opacity"), Opacity);
        if (bRibbon)
        {
            RibbonMaterials[j]->SetVectorParameterValue(TEXT("Tint"), Tint);
            RibbonMaterials[j]->SetScalarParameterValue(TEXT("Opacity"), Opacity);
            DrawRibbon(j, Index);
            continue;
        }
        if (Glow)
        {
            GlowMaterials[j]->SetVectorParameterValue(TEXT("Tint"), Tint);
            GlowMaterials[j]->SetScalarParameterValue(TEXT("Opacity"), Opacity * Clip->GlowOpacity);
        }
        if (Layer.Cells.IsValidIndex(Index))
        {
            Material->SetScalarParameterValue(TEXT("Cell"), float(Layer.Cells[Index]));
        }

        const int32 Stride = Quality == EAssetStudioQuality::Low
            ? (Layer.Count > 2 ? 3 : 1)
            : (Quality == EAssetStudioQuality::Medium && (Layer.bSecondary || Layer.Count > 4) ? 2 : 1);
        const int32 ActiveCount = (Layer.Count + Stride - 1) / Stride;
        Poses.Reset(ActiveCount);
        EndOns.Reset(ActiveCount);
        Fades.Reset(ActiveCount);
        const bool bRain = bSceneContacts && Radius >= 0.01f && !Layer.Landing.IsEmpty() && GetWorld();
        const int32 Row = Layer.Landing.Num() > Layer.Count * 3 ? Index * Layer.Count : 0;
        if (bRain && RainContacts.IsEmpty())
        {
            RainTransform = GetActorTransform().GetScaled(Metres * 100.0);
            RainFrame = Index;
            RainAge = 0.f;
            CachedChannel = RainTraceChannel;
        }
        const bool bHasParticleFades = Layer.ParticleFades.Num() >= (Index + 1) * Layer.Count;
        for (int32 i = 0; i < Layer.Count; i += Stride)
        {
            const float* P = Layer.Samples.GetData() + (Index * Layer.Count + i) * 6;
            // Design +X right, +Y up, +Z towards viewer -> UE +Y, +Z, -X.
            const FVector Center = FVector(-P[2], P[0], P[1]) * (100.f * Metres);
            // Volumetric fans have a fixed yaw per card. Simulated particles use
            // one heading per frame to stay aligned with the 3D velocity.
            const int32 Heading = Layer.Azimuth.Num() > Layer.Count ? Index * Layer.Count + i : i;
            const float Azimuth = Layer.Azimuth.IsValidIndex(Heading) ? Layer.Azimuth[Heading] : 0.f;
            const FVector Right(FMath::Sin(Azimuth), FMath::Cos(Azimuth), 0);
            const FVector Up = Layer.bVertical && !Layer.bSprite ? FVector::UpVector : FVector::ForwardVector;
            const FVector U = Right * FMath::Cos(P[3]) + Up * FMath::Sin(P[3]);
            const FVector V = Up * FMath::Cos(P[3]) - Right * FMath::Sin(P[3]);
            // The engine plane has UV (0,0) at local (-50,-50). Its +Y points down the image.
            const FQuat Rotation = FRotationMatrix::MakeFromXY(U, -V).ToQuat();
            // The engine plane is 100 cm wide. Inactive instances have zero area.
            const FVector Scale(P[4] * Metres, P[5] * Metres, 1.f);
            Poses.Emplace(Rotation, Center, Scale);
            if (bRain && Scale.X > 0.0 && Scale.Y > 0.0)
            {
                ApplyRain(Layer, Row + i, Poses.Last());
            }
            Face(Layer, Poses.Last(), P[3], EndOns.Emplace_GetRef());
            Fades.Add(bHasParticleFades ? Layer.ParticleFades[Index * Layer.Count + i] : 1.f);
        }
        // Standing surfaces: depth shells along the quad's normal, trimmed by quality tier,
        // plus a camera-facing glow at the centre.
        const int32 RawShells = Glow ? Clip->ShellOffsets.Num() : 0;
        const int32 Shells = Quality == EAssetStudioQuality::Low
            ? 0
            : (Quality == EAssetStudioQuality::Medium ? (RawShells + 1) / 2 : RawShells);
        if (Glow)
        {
            GlowPoses.Reset(ActiveCount);
            for (int32 m = 0; m < Shells; ++m)
            {
                for (int32 i = 0; i < ActiveCount; ++i)
                {
                    FTransform Shell = Poses[i];
                    const FVector Size = Shell.GetScale3D() * 100.0;
                    const double Step = Clip->ShellStep * FMath::Max(Size.X, Size.Y);
                    Shell.AddToTranslation(Shell.GetRotation().GetAxisZ() * Step * Clip->ShellOffsets[m]);
                    Poses.Add(Shell);
                    Fades.Add(Clip->ShellFades.IsValidIndex(m) ? Clip->ShellFades[m] : 1.f);
                    EndOns.Add(0.f);
                }
            }
            for (int32 i = 0; i < ActiveCount; ++i)
            {
                const FVector Size = Poses[i].GetScale3D();
                const double G = FMath::Max(0.00001, Clip->GlowScale * FMath::Max(Size.X, Size.Y));
                FTransform Halo(FQuat::Identity, Poses[i].GetTranslation(), FVector(G, G, 1.0));
                float Ignored = 0.f;
                FAssetStudioLayer Sprite;
                Sprite.Facing = 2;
                Face(Sprite, Halo, 0.f, Ignored);
                GlowPoses.Add(Halo);
            }
            if (Glow->GetInstanceCount() != GlowPoses.Num())
            {
                Glow->ClearInstances();
                Glow->AddInstances(GlowPoses, false, false, false);
            }
            else
            {
                Glow->BatchUpdateInstancesTransforms(0, GlowPoses, false, true, true);
            }
        }
        if (Batch->GetInstanceCount() != Poses.Num())
        {
            Batch->ClearInstances();
            Batch->AddInstances(Poses, false, false, false);
        }
        else
        {
            Batch->BatchUpdateInstancesTransforms(0, Poses, false, true, true);
        }
        for (int32 i = 0; i < Poses.Num(); ++i)
        {
            Batch->SetCustomDataValue(i, 0, Fades[i], false);
            Batch->SetCustomDataValue(i, 1, EndOns[i], i == Poses.Num() - 1);
        }
    }
    View = ActorView;
    ViewRight = ActorRight;
    ViewUp = ActorUp;
    DrawArt(Index);
}
