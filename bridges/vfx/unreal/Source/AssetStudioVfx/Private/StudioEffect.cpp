#include "StudioEffect.h"

#include "Camera/PlayerCameraManager.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/PointLightComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Engine/VolumeTexture.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "StudioEffectData.h"
#include "StudioEffectParameters.h"
#include "UObject/UObjectIterator.h"

DEFINE_LOG_CATEGORY_STATIC(LogStudioEffect, Log, All);

namespace P = StudioEffectParameters;

namespace
{
	// The space of an effect is right-handed, with y up and z ahead. These go from there to Unreal's axes and back.
	FVector ToWorldAxes(const FVector& V) { return FVector(V.Z, -V.X, V.Y); }
	FVector FromWorldAxes(const FVector& V) { return FVector(-V.Y, V.Z, V.X); }
	FLinearColor FromWorldTurn(const FQuat& Q) { return FLinearColor(Q.Y, -Q.Z, -Q.X, Q.W); }
	FVector Three(const TArray<float>& V) { return FVector(V[0], V[1], V[2]); }
	FLinearColor Four(const TArray<float>& V)
	{
		return FLinearColor(V.IsValidIndex(0) ? V[0] : 0, V.IsValidIndex(1) ? V[1] : 0, V.IsValidIndex(2) ? V[2] : 0, V.IsValidIndex(3) ? V[3] : 0);
	}
	float On(bool bValue) { return bValue ? 1 : 0; }

	// Speed at a place between two others, no faster than three times the slower side.
	FVector Bent(const FVector& From, const FVector& To, float Seconds, double Slower)
	{
		return Seconds > 0 ? ((To - From) / Seconds).GetClampedToMaxSize(3 * Slower) : FVector::ZeroVector;
	}
	// Between B and C on a smooth line through four places, with the seconds from one to the next. See smoothly in src/vfx/effect.ts.
	FVector Smoothly(const FVector& A, const FVector& B, const FVector& C, const FVector& D, float AB, float BC, float CD, float F)
	{
		const double P0 = AB > 0 ? FVector::Distance(A, B) / AB : 0, P1 = BC > 0 ? FVector::Distance(B, C) / BC : 0, P2 = CD > 0 ? FVector::Distance(C, D) / CD : 0;
		const FVector M = Bent(A, C, AB + BC, FMath::Min(P0, P1)) * BC, N = Bent(B, D, BC + CD, FMath::Min(P1, P2)) * BC;
		return FMath::CubicInterp(B, M, C, N, F);
	}

	/** Layers with nothing but the solid scene in the picture they show: they come before the others. */
	bool ComesFirst(const FStudioEffectDraw& Draw) { return Draw.Blends(TEXT("refract")) || Draw.IsClear(); }
}

// ---------------------------------------------------------------------------------------------- one layer
UStudioEffectLayer::UStudioEffectLayer()
{
	Mobility = EComponentMobility::Movable;
	SetCollisionEnabled(ECollisionEnabled::NoCollision);
	SetGenerateOverlapEvents(false);
	CanCharacterStepUpOn = ECB_No;
	bReceivesDecals = false;
	bAffectDistanceFieldLighting = false;
	bAffectDynamicIndirectLighting = false;
	bVisibleInRayTracing = false;
	bUseAsOccluder = false;
	ShadowCacheInvalidationBehavior = EShadowCacheInvalidationBehavior::Always;
}

FBoxSphereBounds UStudioEffectLayer::CalcBounds(const FTransform& LocalToWorld) const
{
	return FBoxSphereBounds(LocalToWorld.GetLocation(), FVector(Reach), Reach * 1.733f);
}

AStudioEffect::AStudioEffect()
{
	Player = CreateDefaultSubobject<UStudioEffectComponent>(TEXT("Player"));
	RootComponent = Player;
}

void AStudioEffect::SetMoment(float Seconds)
{
	Moment = Seconds;
	Player->SetMoment(Seconds);
}

UStudioEffectComponent::UStudioEffectComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	// After animation has moved the bones that effects are attached to.
	PrimaryComponentTick.TickGroup = TG_PostUpdateWork;
	bTickInEditor = true; // a time line moves what the outside places are bound to
}

// ---------------------------------------------------------------------------------------------- what a game calls
void UStudioEffectComponent::SetEffect(UStudioEffectData* NewEffect)
{
	Release();
	Effect = NewEffect;
}

void UStudioEffectComponent::Play()
{
	Running.Reset();
	Past.Reset();
	for (FOutside& One : Outside) One.Past.Reset();
	Fading = -1;
	Offset = FVector::ZeroVector;
	bPlaying = Build() && AllBound();
	if (!bPlaying)
	{
		Show(); // takes a preview off the stage
		return;
	}
	Enter(0, 0);
	Remember(0);
	Show();
}

void UStudioEffectComponent::Advance()
{
	if (!bPlaying || Running.Num() == 0 || Running.Last().Left >= 0) return;
	Running.Last().Left = 0;
	const int32 Next = Running.Last().Index + 1;
	if (Next < Effect->Header.Phases.Num()) Enter(Next, 0);
}

void UStudioEffectComponent::TriggerHit(FVector Point, FVector Normal)
{
	bHeld = false;
	bFlying = false;
	SetWorldLocation(Point);
	const FVector Up = Normal.GetSafeNormal();
	if (!Up.IsZero() && FVector::DistSquared(Up, FVector::UpVector) > 1e-10)
	{
		const FVector Side = FMath::Abs(Up.Y) < 0.9 ? FVector::RightVector : FVector::ForwardVector;
		SetWorldRotation(FRotationMatrix::MakeFromZY(Up, Side).ToQuat());
	}
	Advance();
}

bool UStudioEffectComponent::FlyTo(FVector Point, FVector Normal, float MetresPerSecond)
{
	if (Build())
	{
		for (const FStudioEffectPhase& Phase : Effect->Header.Phases)
		{
			if (Three(Phase.Travel).IsZero()) continue;
			bFlying = true;
			Goal = Point;
			GoalNormal = Normal;
			Pace = MetresPerSecond;
			return true;
		}
	}
	UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: this effect has no phase that travels"));
	return false;
}

bool UStudioEffectComponent::AttachEffectTo(USceneComponent* Target, FName Socket)
{
	if (!Target || (!Socket.IsNone() && !Target->DoesSocketExist(Socket)))
	{
		UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: nothing to follow, there is no socket '%s' on %s"), *Socket.ToString(), *GetNameSafe(Target));
		return false;
	}
	if (Hand.IsValid()) RemoveTickPrerequisiteComponent(Hand.Get());
	Hand = Target;
	HandSocket = Socket;
	bHeld = true;
	AddTickPrerequisiteComponent(Target);
	Follow();
	return true;
}

TArray<FString> UStudioEffectComponent::GetPoints() const
{
	TArray<FString> Names;
	if (Effect)
		for (const FStudioEffectPoint& Point : Effect->Header.Points) Names.Add(Point.Name);
	return Names;
}

UStudioEffectComponent::FOutside* UStudioEffectComponent::FindPoint(FName Point)
{
	if (!Build())
	{
		UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: cannot bind the place '%s' yet. The component needs an effect that loads, and has to be registered first"), *Point.ToString());
		return nullptr;
	}
	const int32 At = Effect->Header.Points.IndexOfByPredicate([&](const FStudioEffectPoint& Known) { return Known.Name == Point.ToString(); });
	if (At != INDEX_NONE) return &Outside[At];
	UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: this effect has no place '%s', it has %s"), *Point.ToString(), *FString::Join(GetPoints(), TEXT(", ")));
	return nullptr;
}

bool UStudioEffectComponent::BindPoint(FName Point, USceneComponent* Target, FName Socket)
{
	FOutside* One = FindPoint(Point);
	if (!One) return false;
	if (!Target || (!Socket.IsNone() && !Target->DoesSocketExist(Socket)))
	{
		UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: nothing to follow, there is no socket '%s' on %s"), *Socket.ToString(), *GetNameSafe(Target));
		return false;
	}
	One->Source = Target;
	One->Socket = Socket;
	One->bBound = One->bFollows = true;
	AddTickPrerequisiteComponent(Target);
	return true;
}

bool UStudioEffectComponent::SetPoint(FName Point, FVector Location)
{
	FOutside* One = FindPoint(Point);
	if (!One) return false;
	One->At = Location;
	One->bBound = true;
	One->bFollows = false;
	return true;
}

void UStudioEffectComponent::Cancel(float FadeSeconds)
{
	FadeFrom = FMath::Max(FadeSeconds, 0.001f);
	Fading = FadeFrom;
}

void UStudioEffectComponent::Stop()
{
	bPlaying = false;
	Running.Reset();
	Show();
}

void UStudioEffectComponent::ResetForPool()
{
	Stop();
	Past.Reset();
	for (FOutside& One : Outside)
	{
		One.Past.Reset();
		One.bBound = false;
	}
	bHeld = false;
	bFlying = false;
	Fading = -1;
	SetRelativeTransform(FTransform::Identity);
}

void UStudioEffectComponent::CameraShake(FVector Eye, FVector& OutOffset, float& Roll) const
{
	FVector Sum = FVector::ZeroVector;
	float Tilt = 0;
	if (Effect)
	{
		for (const FRunning& State : Running)
		{
			for (const FStudioEffectDraw& Draw : Effect->Header.Phases[State.Index].Draws)
			{
				FBetween At;
				if (!Draw.IsShake() || !AtMoment(Draw, State, At)) continue;
				const FVector Local(Value(Draw, At, 0, 4), Value(Draw, At, 0, 5), Value(Draw, At, 0, 6));
				const FVector Place = Position() + GetComponentQuat().RotateVector(ToWorldAxes(Local) * 100 * SizeNow());
				const float Felt = FMath::Max(0.f, 1 - float(FVector::Distance(Place, Eye)) * 0.01f / Value(Draw, At, 0, 7));
				Sum += FVector(-Value(Draw, At, 0, 2), Value(Draw, At, 0, 0), Value(Draw, At, 0, 1)) * (Felt * Felt);
				Tilt += Value(Draw, At, 0, 3) * Felt * Felt;
			}
		}
	}
	OutOffset = Sum * 100 * Strength();
	Roll = -Tilt * Strength();
}

void UStudioEffectComponent::Seek(float Frame)
{
	bPlaying = false;
	Running.Reset();
	if (!Build()) return;
	const TArray<FStudioEffectPhase>& Phases = Effect->Header.Phases;
	float Start = 0;
	for (int32 i = 0; i < Phases.Num(); ++i)
	{
		const float Lasts = Phases[i].Frames * Phases[i].Repeats, At = Frame - Start;
		Start += Lasts;
		if (At < 0) break;
		if (At < Lasts || (i == Phases.Num() - 1 && Phases[i].Loop)) Running.Add({ i, At, -1, ++NextId });
		else if (At - Lasts <= Phases[i].Tail) Running.Add({ i, At, At - Lasts, ++NextId });
	}
	Offset = Travelled(Frame);
	float Gone = (Frame - Sought) / Effect->Header.Fps;
	Sought = Frame;
	if (Past.Num() == 0 || Gone < 0 || Gone > 0.25f)
	{
		// A jump: it stood here all the time, apart from what the design travels.
		Past.Reset();
		bSettled = false;
		for (int32 i = 0; i < History; ++i)
		{
			Offset = Travelled(Frame - i * HistoryStep() * Effect->Header.Fps);
			Past.Add({ i * HistoryStep(), SizeNow(), Position(), GetComponentQuat() });
		}
		Offset = Travelled(Frame);
		for (FOutside& One : Outside) One.Past.Reset();
		Gone = 0;
	}
	Remember(Gone, Frame);
	Show();
}

void UStudioEffectComponent::Step(float Seconds)
{
	if (!bPlaying || !Build()) return;
	Follow();
	Fly(Seconds);
	Remember(Seconds * Speed);
	const TArray<FStudioEffectPhase>& Phases = Effect->Header.Phases;
	const float Frames = Seconds * Speed * Effect->Header.Fps;
	for (int32 i = 0, Before = Running.Num(); i < Before; ++i)
	{
		const int32 Id = Running[i].Id;
		const FStudioEffectPhase& Phase = Phases[Running[i].Index];
		const float Was = Running[i].Clock;
		Running[i].Clock += Frames;
		if (Running[i].Left >= 0)
		{
			Running[i].Left += Frames;
			continue;
		}
		for (const FStudioEffectMarker& Marker : Effect->Header.Markers)
		{
			if (Marker.Phase == Phase.Id && Passed(Was, Was + Frames, Marker.Frame, Phase)) OnMarkerReached.Broadcast(Marker.Name);
			// A listener may have stopped, started or changed the effect.
			if (!bPlaying || !Running.IsValidIndex(i) || Running[i].Id != Id) return;
		}
		if (Phase.Loop || Running[i].Left >= 0 || Running[i].Clock < Phase.Frames) continue;
		Running[i].Left = Running[i].Clock - Phase.Frames;
		const int32 Next = Running[i].Index + 1;
		if (Next < Phases.Num()) Enter(Next, Running[i].Left);
		if (!bPlaying || !Running.IsValidIndex(i) || Running[i].Id != Id) return;
	}
	Running.RemoveAll([&](const FRunning& State) { return State.Left > Phases[State.Index].Tail; });
	if (Fading >= 0)
	{
		Fading -= Seconds;
		if (Fading < 0) Running.Reset();
	}
	const bool bOver = Running.Num() == 0;
	if (bOver) bPlaying = false;
	Show();
	if (bOver) OnFinished.Broadcast();
}

void UStudioEffectComponent::SetMoment(float Seconds)
{
	const bool bWas = Timed >= 0;
	Timed = Seconds;
#if WITH_EDITOR
	const UWorld* World = GetWorld();
	if (World && !World->IsGameWorld())
	{
		if (Effect && !IsRunningCommandlet()) Seek(Timed >= 0 ? Timed * Effect->Header.Fps : PreviewFrame);
		return;
	}
#endif
	// In a game the bones move after the time line, so the moment is shown when this component has its turn.
	if (bWas && Timed < 0) Stop();
}

void UStudioEffectComponent::Release()
{
	bPlaying = false;
	Running.Reset();
	Past.Reset();
	bSettled = false;
	bBuilt = false;
	Parts.Reset();
	Outside.Reset();
	for (USceneComponent* Thing : Made)
		if (Thing) Thing->DestroyComponent();
	Made.Reset();
	Materials.Reset();
	HistoryTexture = nullptr;
}

int32 UStudioEffectComponent::GetPreviewFrames() const { return Effect ? Effect->Header.Total : 0; }

TArray<FString> UStudioEffectComponent::GetPhases() const
{
	TArray<FString> Names;
	if (Effect)
		for (const FStudioEffectPhase& Phase : Effect->Header.Phases) Names.Add(Phase.Id);
	return Names;
}

TArray<FString> UStudioEffectComponent::GetMarkers() const
{
	TArray<FString> Names;
	if (Effect)
		for (const FStudioEffectMarker& Marker : Effect->Header.Markers) Names.Add(Marker.Name);
	return Names;
}

int32 UStudioEffectComponent::CountShown() const
{
	int32 Count = 0;
	for (const USceneComponent* Thing : Made)
		if (Thing && Thing->IsVisible()) ++Count;
	return Count;
}

// ---------------------------------------------------------------------------------------------- running
void UStudioEffectComponent::BeginPlay()
{
	Super::BeginPlay();
	if (bAutoPlay) Play();
}

void UStudioEffectComponent::OnRegister()
{
	Super::OnRegister();
#if WITH_EDITOR
	const UWorld* World = GetWorld();
	if (Effect && World && !World->IsGameWorld() && !IsTemplate() && !IsRunningCommandlet()) Seek(PreviewFrame);
#endif
}

void UStudioEffectComponent::OnUnregister()
{
	Release();
	Super::OnUnregister();
}

void UStudioEffectComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	const UWorld* World = GetWorld();
	const bool bGame = World && World->IsGameWorld();
	if (Timed >= 0 && Effect)
	{
		if (bGame || Outside.Num() > 0) Seek(Timed * Effect->Header.Fps);
	}
	else if (bGame) Step(DeltaTime);
	if (bGame && bShakesCamera && Running.Num() > 0) Shake();
}

void UStudioEffectComponent::Shake()
{
	const APlayerController* Player = GetWorld()->GetFirstPlayerController();
	APlayerCameraManager* Camera = Player ? Player->PlayerCameraManager : nullptr;
	if (!Camera) return;
	UCameraModifier* Known = Camera->FindCameraModifierByClass(UStudioEffectShake::StaticClass());
	UStudioEffectShake* Shaker = Cast<UStudioEffectShake>(Known ? Known : Camera->AddNewCameraModifier(UStudioEffectShake::StaticClass()));
	if (Shaker) Shaker->Effects.AddUnique(this);
}

bool UStudioEffectShake::ModifyCamera(float DeltaTime, FMinimalViewInfo& View)
{
	Super::ModifyCamera(DeltaTime, View);
	const FQuat Turn(View.Rotation);
	const FVector Eye = View.Location;
	float Tilt = 0;
	Effects.RemoveAll([](const TWeakObjectPtr<const UStudioEffectComponent>& One) { return !One.IsValid(); });
	for (const TWeakObjectPtr<const UStudioEffectComponent>& One : Effects)
	{
		FVector Offset;
		float Roll;
		One->CameraShake(Eye, Offset, Roll);
		View.Location += Turn.RotateVector(Offset);
		Tilt += Roll;
	}
	if (Tilt != 0) View.Rotation = (Turn * FQuat(FRotator(0, 0, Tilt))).Rotator();
	return false; // others may change it as well
}

#if WITH_EDITOR
void UStudioEffectComponent::PostEditChangeProperty(FPropertyChangedEvent& Event)
{
	Super::PostEditChangeProperty(Event);
	const UWorld* World = GetWorld();
	if (!IsRegistered() || !World || World->IsGameWorld()) return;
	if (Event.GetPropertyName() == GET_MEMBER_NAME_CHECKED(UStudioEffectComponent, Effect)) Release();
	if (Effect) Seek(Timed >= 0 ? Timed * Effect->Header.Fps : PreviewFrame);
}

// A bone it is attached to, or somebody's hand, has moved it after its moment was set.
void UStudioEffectComponent::OnUpdateTransform(EUpdateTransformFlags Flags, ETeleportType Teleport)
{
	Super::OnUpdateTransform(Flags, Teleport);
	const UWorld* World = GetWorld();
	if (Timed >= 0 && Effect && bBuilt && World && !World->IsGameWorld()) Seek(Timed * Effect->Header.Fps);
}
#endif

float UStudioEffectComponent::HistoryStep() const { return Effect->Header.Memory / (History - 2); }

float UStudioEffectComponent::SizeNow() const
{
	return FMath::Abs(float(GetComponentScale().X)) * (Radius > 0 ? Radius / Effect->Header.Radius : 1);
}

FVector UStudioEffectComponent::Position() const
{
	return GetComponentLocation() + GetComponentQuat().RotateVector(Offset * 100 * SizeNow());
}

float UStudioEffectComponent::Strength() const
{
	return Intensity * (Fading < 0 ? 1 : FMath::Clamp(Fading / FadeFrom, 0.f, 1.f));
}

void UStudioEffectComponent::Enter(int32 Index, float Clock)
{
	Running.Add({ Index, Clock, -1, ++NextId });
	OnPhaseStarted.Broadcast(Effect->Header.Phases[Index].Id);
}

FVector UStudioEffectComponent::Travelled(float Frame) const
{
	// Phases that travel arrive at the origin when the last phase begins.
	FVector Sum = FVector::ZeroVector;
	float Start = 0;
	for (const FStudioEffectPhase& Phase : Effect->Header.Phases)
	{
		const float Lasts = Phase.Frames * Phase.Repeats;
		Sum -= Three(Phase.Travel) * (FMath::Clamp(Start + Lasts - Frame, 0.f, Lasts) / Effect->Header.Fps);
		Start += Lasts;
	}
	return ToWorldAxes(Sum);
}

void UStudioEffectComponent::Fly(float Seconds)
{
	if (!bFlying || Running.Num() == 0 || Running.Last().Left >= 0) return;
	const FRunning& State = Running.Last();
	const FStudioEffectPhase& Phase = Effect->Header.Phases[State.Index];
	const FVector Travel = ToWorldAxes(Three(Phase.Travel));
	if (Travel.IsZero()) return;
	const FVector Way = Goal - GetComponentLocation();
	const float Far = float(Way.Length());
	float Rate = 100 * (Pace > 0 ? Pace : float(Travel.Length()) * SizeNow());
	if (!Phase.Loop) Rate = Far / FMath::Max((Phase.Frames - State.Clock) / Effect->Header.Fps, FMath::Max(Seconds, 1e-5f));
	const float Reach = Rate * Seconds * Speed;
	if (Far <= Reach)
	{
		TriggerHit(Goal, GoalNormal);
		return;
	}
	const FVector Ahead = Way / Far;
	SetWorldLocationAndRotation(GetComponentLocation() + Ahead * Reach, FQuat::FindBetweenVectors(Travel, Ahead));
}

bool UStudioEffectComponent::Passed(float Before, float Now, float Frame, const FStudioEffectPhase& Phase)
{
	if (!Phase.Loop) return Before <= Frame && Now > Frame;
	const float Span = Phase.Frames;
	return FMath::FloorToFloat((Before - Frame) / Span) < FMath::FloorToFloat((Now - Frame) / Span) || (Before == 0 && Frame == 0);
}

void UStudioEffectComponent::Follow()
{
	if (!bHeld || !Hand.IsValid()) return;
	const FTransform At = Hand->GetSocketTransform(HandSocket);
	SetWorldLocationAndRotation(At.GetLocation(), At.GetRotation());
}

// An actor chosen in the level counts until the game binds something else.
bool UStudioEffectComponent::IsBound(int32 Index)
{
	FOutside& One = Outside[Index];
	if (One.bBound) return true;
	const TObjectPtr<AActor>* Chosen = PointActors.Find(FName(*Effect->Header.Points[Index].Name));
	if (!Chosen || !*Chosen || !(*Chosen)->GetRootComponent()) return false;
	One.Source = (*Chosen)->GetRootComponent();
	One.Socket = NAME_None;
	One.bBound = One.bFollows = true;
	AddTickPrerequisiteComponent(One.Source.Get());
	return true;
}

bool UStudioEffectComponent::AllBound()
{
	Problem.Reset();
	for (int32 i = 0; i < Outside.Num(); ++i)
	{
		if (IsBound(i)) continue;
		Problem = FString::Printf(TEXT("nothing is bound to the place '%s'. Choose an actor under Point Actors, or call BindPoint or SetPoint before Play"),
			*Effect->Header.Points[i].Name);
		UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: %s"), *Problem);
		return false;
	}
	return true;
}

// Adds where an outside place is now to the way it has come. One whose component is gone stays where it was.
void UStudioEffectComponent::Track(FOutside& One, float Seconds) const
{
	for (FSpot& Spot : One.Past) Spot.Age += Seconds;
	if (One.bFollows && One.Source.IsValid()) One.At = One.Source->GetSocketLocation(One.Socket);
	TArray<FSpot>& Spots = One.Past;
	if (Seconds == 0 && Spots.Num() > 0) Spots.RemoveAt(0); // the same moment again
	if (Spots.Num() > 1 && Spots[0].At == One.At && Spots[1].At == One.At) Spots[0].Age = 0;
	else
	{
		const float Way = Spots.Num() > 0 ? Spots[0].Way + float(FVector::Distance(Spots[0].At, One.At)) : 0;
		Spots.Insert(FSpot{ 0, Way, One.At }, 0);
	}
	while (Spots.Num() > 3 && Spots[Spots.Num() - 3].Age > One.Step * (History - 1)) Spots.Pop();
}

// Where an outside place is in the preview. See pointAt in src/vfx/effect.ts.
UStudioEffectComponent::FSpot UStudioEffectComponent::Previewed(const FStudioEffectPoint& Point, float Frame) const
{
	const FStudioEffectPhase& Phase = Effect->Header.Phases.Last();
	const int32 Last = Point.Frames - 1, First = FMath::FloorToInt32(Frame) - 1;
	FVector At[4];
	float Way[4];
	for (int32 k = 0; k < 4; ++k)
	{
		// A loop at the end goes on after the preview; anything else stays where it was.
		const int32 i = First + k, Turns = Phase.Loop && i > Last ? (i - Last + Phase.Frames - 1) / Phase.Frames : 0;
		const float* Row = Point.Way.GetData() + FMath::Clamp(i - Turns * Phase.Frames, 0, Last) * 4;
		At[k] = FVector(Row[0], Row[1], Row[2]);
		Way[k] = Row[3] + (Turns > 0 ? Turns * (Point.Way[Last * 4 + 3] - Point.Way[(Last - Phase.Frames) * 4 + 3]) : 0);
	}
	const float F = Frame - FMath::FloorToFloat(Frame), Size = SizeNow();
	// The way of the preview itself, which moves the layers, does not carry an outside place along.
	const FVector Local = ToWorldAxes(Smoothly(At[0], At[1], At[2], At[3], 1, 1, 1, F)) * 100 * Size;
	return { 0, FMath::Lerp(Way[1], Way[2], F) * 100 * Size, GetComponentLocation() + GetComponentQuat().RotateVector(Local) };
}

// Remembers where the effect and the outside places were, so that what is left behind stays there.
void UStudioEffectComponent::Remember(float Seconds, float Frame)
{
	if (!bBuilt) return;
	const FMoment Now{ 0, SizeNow(), Position(), GetComponentQuat() };
	const auto Same = [](const FMoment& A, const FMoment& B) { return A.At == B.At && A.Size == B.Size && A.Turn == B.Turn; };
	for (FMoment& Moment : Past) Moment.Age += Seconds;
	const float Span = HistoryStep() * (History - 1);
	const bool bStill = Past.Num() > 0 && Same(Past[0], Now);
	const bool bAgain = Seconds == 0 && Past.Num() > 0; // the same moment, seen from another place
	if (bAgain || (bStill && Past.Num() > 1 && Same(Past[1], Now))) Past[0] = Now; // standing still needs only its first and last moment
	else Past.Insert(Now, 0);
	while (Past.Num() > 2 && Past[Past.Num() - 2].Age > Span) Past.Pop();
	const bool bRests = bStill && Outside.Num() == 0 && (Past.Num() == 1 || Past[1].Age >= Span);
	if (bRests && bSettled) return;
	bSettled = bRests;
	Anchor = Now.At;
	const int32 Rows = 2 + Outside.Num();
	FVector4f* Places = new FVector4f[History * Rows];
	for (int32 i = 0, k = 0; i < History; ++i)
	{
		const float Age = i * HistoryStep();
		while (k + 1 < Past.Num() && Past[k + 1].Age < Age) ++k;
		const FMoment &A = Past[k], &B = Past[FMath::Min(k + 1, Past.Num() - 1)];
		const float F = B.Age <= A.Age ? 0 : FMath::Clamp((Age - A.Age) / (B.Age - A.Age), 0.f, 1.f);
		const FVector At = FromWorldAxes((FMath::Lerp(A.At, B.At, F) - Anchor) * 0.01);
		const FLinearColor Turn = FromWorldTurn(FQuat::Slerp(A.Turn, B.Turn, F));
		Places[i] = FVector4f(At.X, At.Y, At.Z, FMath::Lerp(A.Size, B.Size, F));
		Places[History + i] = FVector4f(Turn.R, Turn.G, Turn.B, Turn.A);
	}
	Spread.Init(0, Outside.Num());
	for (int32 w = 0; w < Outside.Num(); ++w)
	{
		FOutside& One = Outside[w];
		const bool bPreviews = Frame >= 0 && !IsBound(w);
		if (!bPreviews) Track(One, Seconds);
		const TArray<FSpot>& Spots = One.Past;
		for (int32 i = 0, k = 0; i < History; ++i)
		{
			const float Age = i * One.Step;
			FSpot Spot;
			if (bPreviews) Spot = Previewed(Effect->Header.Points[w], Frame - Age * Effect->Header.Fps);
			else
			{
				while (k + 1 < Spots.Num() && Spots[k + 1].Age < Age) ++k;
				const FSpot &A = Spots[FMath::Max(k - 1, 0)], &B = Spots[k], &C = Spots[FMath::Min(k + 1, Spots.Num() - 1)], &D = Spots[FMath::Min(k + 2, Spots.Num() - 1)];
				const float Gap = C.Age - B.Age, F = Gap > 0 ? FMath::Clamp((Age - B.Age) / Gap, 0.f, 1.f) : 0;
				Spot.At = Smoothly(A.At, B.At, C.At, D.At, B.Age - A.Age, Gap, D.Age - C.Age, F);
				Spot.Way = FMath::Lerp(B.Way, C.Way, F);
			}
			Spread[w] = FMath::Max(Spread[w], float(FVector::Distance(Spot.At, Anchor)));
			const FVector At = FromWorldAxes((Spot.At - Anchor) * 0.01);
			Places[History * (2 + w) + i] = FVector4f(At.X, At.Y, At.Z, Spot.Way * 0.01f);
		}
	}
	HistoryTexture->UpdateTextureRegions(0, 1, new FUpdateTextureRegion2D(0, 0, 0, 0, History, Rows), History * sizeof(FVector4f), sizeof(FVector4f),
		reinterpret_cast<uint8*>(Places), [](uint8* Data, const FUpdateTextureRegion2D* Region)
		{
			delete[] reinterpret_cast<FVector4f*>(Data);
			delete Region;
		});
}

// The two rows around a moment of a layer. False when it has not begun or is over.
bool UStudioEffectComponent::AtMoment(const FStudioEffectDraw& Draw, const FRunning& State, FBetween& Out) const
{
	const FStudioEffectPhase& Phase = Effect->Header.Phases[State.Index];
	const float Clock = Phase.Loop ? FMath::Fmod(State.Clock, float(Phase.Frames)) : State.Clock, Row = Clock - Draw.First;
	Out.Seconds = Clock / Effect->Header.Fps;
	if (Phase.Loop)
	{
		Out.A = int32(Row) % Draw.Frames;
		Out.B = (Out.A + 1) % Draw.Frames;
	}
	else
	{
		if (Row < 0 || Row > Draw.Frames - 1) return false;
		Out.A = int32(Row);
		Out.B = FMath::Min(Out.A + 1, Draw.Frames - 1);
	}
	Out.F = Row - FMath::FloorToFloat(Row);
	return true;
}

float UStudioEffectComponent::Value(const FStudioEffectDraw& Draw, const FBetween& At, int32 Row, int32 K)
{
	return FMath::Lerp(Draw.Track[(At.A * Draw.Count + Row) * 8 + K], Draw.Track[(At.B * Draw.Count + Row) * 8 + K], At.F);
}

const FStudioEffectDraw& UStudioEffectComponent::DrawOf(const FPart& Part) const { return Effect->Header.Phases[Part.Phase].Draws[Part.Draw]; }

void UStudioEffectComponent::Show()
{
	if (!bBuilt) return;
	const float Power = Strength(), Size = SizeNow();
	const FVector Here = FromWorldAxes((Position() - Anchor) * 0.01);
	const FLinearColor Turned = FromWorldTurn(GetComponentQuat()), Placed(Here.X, Here.Y, Here.Z, Size);
	// How far what was left behind may lie from where the layers stand, in centimetres.
	float Way = 0, Largest = Size;
	for (const FMoment& Moment : Past)
	{
		Way = FMath::Max(Way, float(FVector::Distance(Moment.At, Anchor)));
		Largest = FMath::Max(Largest, Moment.Size);
	}
	const float Share = Quality == EStudioEffectQuality::High ? 1 : Quality == EStudioEffectQuality::Medium ? 0.7f : 0.4f;
	bool bKeyed = false;
	FLinearColor KeyWay(ForceInit), KeyColour(ForceInit), Base(ForceInit);
	for (FPart& Part : Parts)
	{
		const FStudioEffectDraw& Draw = DrawOf(Part);
		const FRunning* State = Running.FindByPredicate([&](const FRunning& R) { return R.Index == Part.Phase; });
		FBetween At;
		const bool bOn = State && Power > 0 && AtMoment(Draw, *State, At);
		if (Draw.IsLight())
		{
			ShowLamps(Part, State, bOn, At, Power);
			continue;
		}
		UStudioEffectLayer* Layer = Part.Layer.Get();
		UMaterialInstanceDynamic* Material = Part.Material.Get();
		if (!Layer || !Material) continue; // destroyed from outside together with its actor
		Layer->SetVisibility(bOn);
		if (!bOn) continue;
		float Times = Draw.Attached ? Size : Largest, Away = Draw.Attached ? 100 * float(Here.Length()) : Way;
		if (Draw.IsStrip() && Draw.Held[0] >= 0)
		{
			// Wherever the outside places are, and as far around them as the line is stretched.
			Away = FMath::Max(Spread[Draw.Held[0]], Draw.Held[1] >= 0 ? Spread[Draw.Held[1]] : 0);
			Times = Largest + (Draw.Chord > 0 ? 2 * Away * 0.01f / Draw.Chord : 0);
		}
		Layer->Reach = 1 + 100 * Draw.Reach * Times + Away;
		Layer->SetWorldLocation(Anchor);
		Layer->UpdateBounds();
		Layer->MarkRenderTransformDirty();
		Material->SetVectorParameterValue(P::Moment, FLinearColor(At.A, At.B, At.F, At.Seconds));
		// Swarms thin out, single things stay.
		const int32 Shown = !Draw.Body && Draw.Count > 16 ? int32(Draw.Count * Share) : Draw.Count;
		Material->SetVectorParameterValue(P::State, FLinearColor(State->Clock, State->Left, Power, Shown));
		Material->SetVectorParameterValue(P::Tint, FLinearColor(Tint.R, Tint.G, Tint.B, Share));
		Material->SetVectorParameterValue(P::Turned, Turned);
		Material->SetVectorParameterValue(P::Placed, Placed);
		if (!Draw.IsGas()) continue;
		if (!bKeyed) FindKey(KeyWay, KeyColour, Base);
		bKeyed = true;
		float Mix = 0;
		if (!Draw.Gas.IsEmpty())
		{
			const TArray<TObjectPtr<UVolumeTexture>>& Frames = Effect->GasFrames(Draw.Gas);
			const float Now = Draw.Track[At.A], Moment = Now + FMath::Max(0.f, Draw.Track[At.B] - Now) * At.F;
			const int32 i = FMath::Clamp(int32(Moment), 0, Frames.Num() - 1);
			Material->SetTextureParameterValue(P::GasA, Frames[i]);
			Material->SetTextureParameterValue(P::GasB, Frames[FMath::Min(i + 1, Frames.Num() - 1)]);
			Mix = Moment - i;
		}
		KeyWay.A = Mix;
		Material->SetVectorParameterValue(P::KeyWay, KeyWay);
		Material->SetVectorParameterValue(P::KeyColor, KeyColour);
		Material->SetVectorParameterValue(P::Base, Base);
	}
}

void UStudioEffectComponent::ShowLamps(FPart& Part, const FRunning* State, bool bOn, const FBetween& At, float Power)
{
	const FStudioEffectDraw& Draw = DrawOf(Part);
	const float Fade = Effect->Header.Phases[Part.Phase].Fade;
	if (bOn && Fade > 0)
	{
		Power *= FMath::Clamp(State->Clock / Fade, 0.f, 1.f);
		if (State->Left >= 0) Power *= FMath::Clamp(1 - State->Left / Fade, 0.f, 1.f);
	}
	for (int32 i = 0; i < Part.Lamps.Num(); ++i)
	{
		UPointLightComponent* Lamp = Part.Lamps[i].Get();
		if (!Lamp) continue;
		const float Range = bOn ? Value(Draw, At, i, 3) * SizeNow() : 0;
		const FLinearColor Light = bOn
			? FLinearColor(Value(Draw, At, i, 4) * Tint.R, Value(Draw, At, i, 5) * Tint.G, Value(Draw, At, i, 6) * Tint.B, 1) * Power : FLinearColor::Black;
		const float Top = FMath::Max3(Light.R, Light.G, Light.B);
		const bool bShines = Top > 1e-5f && Range > 0;
		Lamp->SetVisibility(bShines);
		if (!bShines) continue;
		const FVector Local(Value(Draw, At, i, 0), Value(Draw, At, i, 1), Value(Draw, At, i, 2));
		Lamp->SetWorldLocation(Position() + GetComponentQuat().RotateVector(ToWorldAxes(Local) * 100 * SizeNow()));
		Lamp->SetAttenuationRadius(Range * 100);
		Lamp->SetLightColor(FLinearColor(Light.R / Top, Light.G / Top, Light.B / Top, 1));
		Lamp->SetIntensity(Top); // the tables hold candela as well
		Lamp->SetCastShadows(Draw.Shadows && Quality == EStudioEffectQuality::High);
	}
}

// Light that smoke catches from the level: direction, colour as the level measures it, and what fills the shadows, as it is seen.
void UStudioEffectComponent::FindKey(FLinearColor& Way, FLinearColor& Colour, FLinearColor& Base)
{
	UDirectionalLightComponent* Sun = KeyLight;
	if (!Sun)
	{
		if (!FoundSun.IsValid() && FMath::Abs(FPlatformTime::Seconds() - Searched) > 1)
		{
			Searched = FPlatformTime::Seconds();
			for (TObjectIterator<UDirectionalLightComponent> It; It; ++It)
				if (It->GetWorld() == GetWorld() && It->IsRegistered() && It->IsVisible() && (!FoundSun.IsValid() || It->Intensity > FoundSun->Intensity)) FoundSun = *It;
		}
		Sun = FoundSun.Get();
	}
	if (!Sun || !Sun->IsVisible())
	{
		Way = FLinearColor(-0.5f, 1, 0.6f, 0) * (1 / FMath::Sqrt(1.61f));
		Colour = FLinearColor(0, 0, 0, 0);
		Base = Around;
		return;
	}
	const FVector Towards = FromWorldAxes(-Sun->GetForwardVector());
	Way = FLinearColor(Towards.X, Towards.Y, Towards.Z, 0);
	Colour = Sun->GetColoredLightBrightness() * (1 / UE_PI);
	Base = Around;
}

// ---------------------------------------------------------------------------------------------- building
bool UStudioEffectComponent::Build()
{
	if (bBuilt) return true;
	Problem = Effect ? Effect->Problem() : TEXT("no effect data");
	if (!Problem.IsEmpty())
	{
		UE_LOG(LogStudioEffect, Error, TEXT("StudioEffect: %s"), *Problem);
		return false;
	}
	if (!IsRegistered()) return false;
	for (const FStudioEffectPoint& Point : Effect->Header.Points) Outside.AddDefaulted_GetRef().Step = Point.Memory / (History - 2);
	// Two rows for where the effect was, place and turn, and one for each outside place.
	HistoryTexture = UTexture2D::CreateTransient(History, 2 + Outside.Num(), PF_A32B32G32R32F);
	HistoryTexture->SRGB = false;
	HistoryTexture->Filter = TF_Nearest;
	HistoryTexture->AddressX = HistoryTexture->AddressY = TA_Clamp;
	HistoryTexture->NeverStream = true;
	HistoryTexture->CompressionSettings = TC_HDR_F32;
	HistoryTexture->UpdateResource();
	for (int32 Phase = 0; Phase < Effect->Header.Phases.Num(); ++Phase)
	{
		const TArray<FStudioEffectDraw>& Draws = Effect->Header.Phases[Phase].Draws;
		for (int32 i = 0; i < Draws.Num(); ++i)
		{
			if (Draws[i].IsLight()) AddLamps(Phase, i);
			else if (!Draws[i].IsShake())
			{
				// The engine keeps no depth of what is translucent, so a clear body is drawn twice: its far sides, then its near ones over them.
				if (Draws[i].IsClear()) AddLayer(Phase, i, true);
				AddLayer(Phase, i, false);
			}
		}
	}
	bBuilt = true;
	bSettled = false;
	return true;
}

void UStudioEffectComponent::AddLamps(int32 Phase, int32 Index)
{
	FPart& Part = Parts.AddDefaulted_GetRef();
	Part.Phase = Phase;
	Part.Draw = Index;
	for (int32 i = 0; i < DrawOf(Part).Count; ++i)
	{
		UPointLightComponent* Lamp = NewObject<UPointLightComponent>(this, NAME_None, RF_Transient);
		Lamp->SetMobility(EComponentMobility::Movable);
		Lamp->SetupAttachment(this);
		Lamp->SetUsingAbsoluteLocation(true);
		Lamp->bUseInverseSquaredFalloff = true;
		Lamp->IntensityUnits = ELightUnits::Candelas;
		// Light of the effect is as bright on the screen as in the workshop, whatever the exposure of the view.
		Lamp->InverseExposureBlend = 1;
		Lamp->SetVisibility(false);
		Lamp->RegisterComponent();
		Made.Add(Lamp);
		Part.Lamps.Add(Lamp);
	}
}

void UStudioEffectComponent::AddLayer(int32 PhaseIndex, int32 Index, bool bFar)
{
	FPart& Part = Parts.AddDefaulted_GetRef();
	Part.Phase = PhaseIndex;
	Part.Draw = Index;
	const FStudioEffectPhase& Phase = Effect->Header.Phases[PhaseIndex];
	const FStudioEffectDraw& Draw = DrawOf(Part);
	const bool bGas = Draw.IsGas(), bStrip = Draw.IsStrip();

	UMaterialInstanceDynamic* M = UMaterialInstanceDynamic::Create(Effect->MaterialOf(Draw), this);
	Materials.Add(M);
	M->SetTextureParameterValue(P::Data, Effect->TableTexture());
	M->SetTextureParameterValue(P::History, HistoryTexture);
	const float Facing = bGas ? 0 : bStrip
		? UStudioEffectData::Place(Draw.Facing, { TEXT("flat"), TEXT("camera") })
		: UStudioEffectData::Place(Draw.Facing, { TEXT("none"), TEXT("camera"), TEXT("axis") });
	M->SetVectorParameterValue(P::Rows, FLinearColor(FMath::Max(0, Draw.Rows), Draw.Count, UStudioEffectData::TexelsOf(Draw.Type), Facing));
	M->SetVectorParameterValue(P::Steady, FLinearColor(Phase.Fade, Draw.Length, On(Draw.Body && Phase.Loop && Draw.Length == Phase.Frames), On(Draw.Body)));
	const float ColorBy = bGas ? 0 : UStudioEffectData::Place(Draw.Look.ColorBy, { TEXT("life"), TEXT("value"), TEXT("along"), TEXT("across"), TEXT("grazing") });
	M->SetVectorParameterValue(P::Looks, FLinearColor(On(Draw.Attached), HistoryStep(), Draw.Look.Lut, ColorBy));
	if (bGas)
	{
		M->SetTextureParameterValue(P::Lattice, Effect->LatticeTexture());
		const float Field = UStudioEffectData::Place(Draw.Field, { TEXT("recorded"), TEXT("ellipsoid"), TEXT("column"), TEXT("slab"), TEXT("torus") });
		M->SetVectorParameterValue(P::GasKind, FLinearColor(Field, Draw.Param, Draw.Detail, Draw.DetailScale));
		FLinearColor Drift = Four(Draw.Drift);
		Drift.A = Draw.Ramp;
		M->SetVectorParameterValue(P::Drift, Drift);
		M->SetVectorParameterValue(P::GasMore, FLinearColor(Phase.Loop ? Phase.Frames / float(Effect->Header.Fps) : 0, Draw.Skin, 0, 0));
	}
	else
	{
		const FStudioEffectLook& Look = Draw.Look;
		M->SetTextureParameterValue(P::Mask, Effect->PictureTexture(Look.Mask));
		if (Look.Blend == TEXT("lit"))
		{
			auto SetMap = [&](FName TextureKey, FName RowU, FName RowV, const FString& Image, const TArray<float>& U, const TArray<float>& V)
			{
				// A material can be reused by a draw without this map. Clear its enable/gain and both rows.
				const bool bMap = !Image.IsEmpty();
				M->SetVectorParameterValue(RowU, bMap ? Four(U) : FLinearColor::Transparent);
				M->SetVectorParameterValue(RowV, bMap ? Four(V) : FLinearColor::Transparent);
				if (bMap) M->SetTextureParameterValue(TextureKey, Effect->PictureTexture(Image));
			};
			SetMap(P::MetalRough, P::MetalRoughU, P::MetalRoughV, Look.MetalRough, Look.MetalRoughU, Look.MetalRoughV);
			SetMap(P::DetailNormal, P::DetailNormalU, P::DetailNormalV, Look.DetailNormal, Look.DetailNormalU, Look.DetailNormalV);
			SetMap(P::Occlusion, P::OcclusionU, P::OcclusionV, Look.Occlusion, Look.OcclusionU, Look.OcclusionV);
		}
		if (UTexture2D* Noise = Effect->PictureTexture(TEXT("noise"))) M->SetTextureParameterValue(P::Noise, Noise);
		M->SetVectorParameterValue(P::Kinds, FLinearColor(On(Draw.Relief), On(Draw.Curved), On(bStrip), On(bStrip && Draw.Rows < 0)));
		if (bStrip)
		{
			M->SetVectorParameterValue(P::Lines, FLinearColor(Draw.Lines, Draw.Sets, Draw.Strips, Draw.Points));
		}
		else
		{
			// Instances use this vertex table parameter for their morph samples.
			const FStudioEffectGeometry& Shape = Effect->Header.Geometries[Draw.Geometry];
			M->SetVectorParameterValue(P::Lines, FLinearColor(Shape.PoseBase, Shape.Vertices, Shape.PoseCount, 0));
		}
		M->SetVectorParameterValue(P::More, FLinearColor(Draw.Texels, Draw.Hold, Look.Roughness, Look.Metallic));
		M->SetVectorParameterValue(P::Axis, Four(Draw.Normal));
		const auto StepOf = [&](int32 Which) { return Outside.IsValidIndex(Which) ? Outside[Which].Step : 1.f; };
		M->SetVectorParameterValue(P::Held, bStrip ? FLinearColor(Draw.Held[0], Draw.Held[1], StepOf(Draw.Held[0]), StepOf(Draw.Held[1])) : FLinearColor(-1, -1, 1, 1));
		M->SetVectorParameterValue(P::Rope, FLinearColor(Draw.Chord, Draw.Metres, Draw.Tile, Draw.Look.Mapping));
		M->SetVectorParameterValue(P::Channel, Four(Look.Noise));
		M->SetVectorParameterValue(P::ScaleFlow, FLinearColor(Look.Scale[0], Look.Scale[1], Look.Flow[0], Look.Flow[1]));
		M->SetVectorParameterValue(P::Sheet, FLinearColor(Look.Sheet[0], Look.Sheet[1], Look.Sheet[2], Look.Blend == TEXT("lit") ? float(Look.Response) : On(Look.Blend == TEXT("mix"))));
		M->SetVectorParameterValue(P::Wear, FLinearColor(Look.Amount, Look.Warp, Look.Edge, Look.Rim));
		M->SetVectorParameterValue(P::Clear, FLinearColor(Look.Clear, Look.Bump, On(bFar), On(Look.Rgba)));
	}

	UStudioEffectLayer* Layer = NewObject<UStudioEffectLayer>(this, NAME_None, RF_Transient);
	Layer->SetupAttachment(this);
	Layer->SetUsingAbsoluteLocation(true);
	Layer->SetUsingAbsoluteRotation(true);
	Layer->SetUsingAbsoluteScale(true);
	Layer->SetStaticMesh(Draw.Mesh);
	Layer->SetMaterial(0, M);
	Layer->SetCastShadow(Draw.Blends(TEXT("lit")) && !bFar);
	Layer->bCastShadowAsTwoSided = Draw.IsClear();
	Layer->bReverseCulling = bFar;
	// Layers of one effect are drawn in the order of the list. All of them stand in one place, so against other things the
	// effect is sorted by its distance.
	const int32 Turn = ComesFirst(Draw) ? 2 * (Phase.Draws.Last().Order - Draw.Order) + (bFar ? 1 : 0) : -1 - Draw.Order;
	Layer->SetTranslucencySortDistanceOffset(0.1f * Turn);
	Layer->SetVisibility(false);
	Layer->RegisterComponent();
	Made.Add(Layer);
	Part.Layer = Layer;
	Part.Material = M;
}
