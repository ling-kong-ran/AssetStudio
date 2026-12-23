#include "StudioScene.h"

#include "Animation/AnimSequenceBase.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "Camera/CameraActor.h"
#include "Components/AudioComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/World.h"
#include "Kismet/GameplayStatics.h"
#include "Sound/SoundBase.h"
#include "StudioEffect.h"

DEFINE_LOG_CATEGORY_STATIC(LogStudioScene, Log, All);

namespace
{
	/** The skeletal meshes of an actor and of everything attached to it. */
	TArray<USkeletalMeshComponent*> Bodies(const AActor* Actor)
	{
		TArray<AActor*> All;
		Actor->GetAttachedActors(All, true, true);
		All.Insert(const_cast<AActor*>(Actor), 0);
		TArray<USkeletalMeshComponent*> Found;
		for (const AActor* One : All)
		{
			TInlineComponentArray<USkeletalMeshComponent*> Here(One);
			Found.Append(Here);
		}
		return Found;
	}
}

AStudioScene::AStudioScene()
{
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	PrimaryActorTick.bCanEverTick = true;
	// After the bodies have moved by themselves, and before the effects look for the bones they are at.
	PrimaryActorTick.TickGroup = TG_PostPhysics;
}

void AStudioScene::BeginPlay()
{
	Super::BeginPlay();
	for (FStudioSceneEffect& Track : Effects) Track.bPlaced = false;
	EvaluateAt(0);
}

void AStudioScene::EndPlay(const EEndPlayReason::Type Reason)
{
	Hush();
	Super::EndPlay(Reason);
}

void AStudioScene::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	const float From = Elapsed;
	float To = From + DeltaSeconds;
	Sound(From, FMath::Min(To, Duration));
	if (To >= Duration)
	{
		To = Duration > 0 ? FMath::Fmod(To, Duration) : 0;
		Hush();
		for (FStudioSceneEffect& Track : Effects) Track.bPlaced = false;
		Sound(0, To);
	}
	EvaluateAt(To);
}

#if WITH_EDITOR
void AStudioScene::PostEditChangeProperty(FPropertyChangedEvent& Event)
{
	Super::PostEditChangeProperty(Event);
	const UWorld* World = GetWorld();
	if (World && !World->IsGameWorld() && !IsTemplate()) EvaluateAt(PreviewSeconds);
}
#endif

void AStudioScene::EvaluateAt(float Seconds)
{
	Elapsed = Seconds;
	const FString Before = Problem;
	Problem.Reset();
	Pose(Seconds);
	bool bMoved = false;
	for (int32 i = 0; i < Effects.Num(); ++i)
	{
		FStudioSceneEffect& Track = Effects[i];
		if (!Track.Effect)
		{
			Problem = FString::Printf(TEXT("effect %d of the scene is missing"), i);
			continue;
		}
		if (Seconds < Track.Start) Track.bPlaced = false;
		if (!Track.Holder.Actor || (Track.bDetachAtStart && Track.bPlaced)) continue;
		if (Track.bDetachAtStart && Seconds > Track.Start)
		{
			// It stays where the bone was when the effect began, also after a jump.
			Pose(Track.Start);
			bMoved = true;
		}
		else if (bMoved)
		{
			Pose(Seconds);
			bMoved = false;
		}
		FVector At;
		if (Seek(Track.Holder, Track.Effect->GetName(), At)) Track.Effect->SetActorLocation(At);
		Track.bPlaced = Seconds >= Track.Start;
	}
	if (bMoved) Pose(Seconds);
	// The level editor saves where a camera stands, so it is only shaken in a game.
	const UWorld* World = GetWorld();
	const bool bShakes = View && World && World->IsGameWorld();
	if (bShakes && !bViewKnown)
	{
		ViewStood = View->GetActorTransform();
		bViewKnown = true;
	}
	FVector Shake = FVector::ZeroVector;
	float Tilt = 0;
	for (FStudioSceneEffect& Track : Effects)
	{
		if (!Track.Effect) continue;
		UStudioEffectComponent* Player = Track.Effect->Player;
		if (!Track.bVisible || Seconds < Track.Start)
		{
			Player->Stop();
			continue;
		}
		for (const TPair<FName, FStudioScenePlace>& Point : Track.Points)
		{
			FVector At;
			if (Seek(Point.Value, Track.Effect->GetName() + TEXT(", ") + Point.Key.ToString(), At) && !Player->SetPoint(Point.Key, At))
				Problem = FString::Printf(TEXT("%s has no outside point '%s'"), *Track.Effect->GetName(), *Point.Key.ToString());
		}
		// Effects are drawn at 30 frames a second whatever the rate of the scene.
		Player->Seek((Seconds - Track.Start) * 30);
		if (!Player->GetProblem().IsEmpty()) Problem = Track.Effect->GetName() + TEXT(": ") + Player->GetProblem();
		if (!bShakes) continue;
		FVector Offset;
		float Roll;
		Player->CameraShake(ViewStood.GetLocation(), Offset, Roll);
		Shake += Offset;
		Tilt += Roll;
	}
	if (bShakes)
	{
		View->SetActorTransform(ViewStood);
		View->AddActorLocalOffset(Shake);
		View->AddActorLocalRotation(FRotator(0, 0, Tilt));
	}
	if (!Problem.IsEmpty() && Problem != Before) UE_LOG(LogStudioScene, Error, TEXT("StudioScene: %s"), *Problem);
}

void AStudioScene::Pose(float Seconds)
{
	for (int32 i = 0; i < Motions.Num(); ++i)
	{
		const FStudioSceneMotion& Track = Motions[i];
		if (!Track.Body || !Track.Clip)
		{
			Problem = FString::Printf(TEXT("motion %d of the scene has no body or no clip"), i);
			continue;
		}
		const float Length = Track.Clip->GetPlayLength(), At = FMath::Max(0.f, Seconds - Track.Start) * Track.Speed;
		TInlineComponentArray<USkeletalMeshComponent*> Here(Track.Body.Get());
		for (USkeletalMeshComponent* Body : Here)
		{
			UAnimSingleNodeInstance* Playing = Body->GetSingleNodeInstance();
			if (Body->GetAnimationMode() != EAnimationMode::AnimationSingleNode || !Playing || Playing->GetCurrentAsset() != Track.Clip)
			{
				Body->SetAnimationMode(EAnimationMode::AnimationSingleNode);
				Body->SetAnimation(Track.Clip);
			}
			Body->Stop();
			Body->SetPosition(Track.bLoop && Length > 0 ? FMath::Fmod(At, Length) : FMath::Min(At, Length), false);
			// At once, because effects are put at the bones next.
			Body->TickAnimation(0, false);
			Body->RefreshBoneTransforms();
			Body->FinalizeBoneTransform();
			Body->UpdateComponentToWorld();
			Body->MarkRenderDynamicDataDirty();
		}
	}
}

bool AStudioScene::FindPlace(const FStudioScenePlace& Place, FVector& Location)
{
	if (!Place.Actor) return false;
	FTransform At = Place.Actor->GetActorTransform();
	if (!Place.Bone.IsNone())
	{
		const TArray<USkeletalMeshComponent*> All = Bodies(Place.Actor);
		USkeletalMeshComponent* const* Body = All.FindByPredicate([&](const USkeletalMeshComponent* One) { return One->DoesSocketExist(Place.Bone); });
		if (!Body) return false;
		At = (*Body)->GetSocketTransform(Place.Bone);
	}
	Location = At.GetLocation() + At.GetRotation().RotateVector(Place.Offset);
	return true;
}

bool AStudioScene::Seek(const FStudioScenePlace& Place, const FString& WantedBy, FVector& Location)
{
	if (FindPlace(Place, Location)) return true;
	Problem = FString::Printf(TEXT("there is no bone '%s' on %s for %s"), *Place.Bone.ToString(), *GetNameSafe(Place.Actor), *WantedBy);
	return false;
}

void AStudioScene::Sound(float From, float To)
{
	for (const FStudioSceneSound& Track : Sounds)
	{
		if (Track.bMuted || !Track.Sound || Track.Start < From || Track.Start >= To) continue;
		Sounding.RemoveAll([](const TObjectPtr<UAudioComponent>& One) { return !One || !One->IsPlaying(); });
		if (UAudioComponent* Made = UGameplayStatics::SpawnSound2D(this, Track.Sound, Track.Volume)) Sounding.Add(Made);
	}
}

void AStudioScene::Hush()
{
	for (UAudioComponent* One : Sounding)
		if (One) One->Stop();
	Sounding.Reset();
}
