#pragma once

#include "CoreMinimal.h"
#include "Camera/CameraModifier.h"
#include "Components/SceneComponent.h"
#include "Components/StaticMeshComponent.h"
#include "GameFramework/Actor.h"
#include "StudioEffect.generated.h"

class UDirectionalLightComponent;
class UMaterialInstanceDynamic;
class UPointLightComponent;
class UStudioEffectData;
class UTexture2D;
struct FStudioEffectDraw;
struct FStudioEffectPhase;
struct FStudioEffectPoint;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FStudioEffectNamed, const FString&, Name);
DECLARE_DYNAMIC_MULTICAST_DELEGATE(FStudioEffectEnded);

UENUM(BlueprintType)
enum class EStudioEffectQuality : uint8 { Low, Medium, High };

/** One layer of an effect. Its corners are placed by the material, so it is told how far they reach. */
UCLASS(NotBlueprintable, HideDropdown)
class ASSETSTUDIOVFX_API UStudioEffectLayer : public UStaticMeshComponent
{
	GENERATED_BODY()

public:
	UStudioEffectLayer();
	/** Centimetres around the place where the effect stands. */
	float Reach = 1;
	virtual FBoxSphereBounds CalcBounds(const FTransform& LocalToWorld) const override;
};

/**
 * Replays an AssetStudio effect. Nothing is simulated here: every frame is read from the compiled tables.
 *
 * An effect is a row of phases. A phase that plays once goes on by itself; one that loops, such as a flight, waits for
 * Advance or TriggerHit. Up is Z and forward is X.
 */
UCLASS(ClassGroup = (AssetStudio), meta = (BlueprintSpawnableComponent))
class ASSETSTUDIOVFX_API UStudioEffectComponent : public USceneComponent
{
	GENERATED_BODY()

public:
	UStudioEffectComponent();

	UPROPERTY(BlueprintAssignable, Category = "Effect") FStudioEffectNamed OnPhaseStarted;
	UPROPERTY(BlueprintAssignable, Category = "Effect") FStudioEffectNamed OnMarkerReached;
	UPROPERTY(BlueprintAssignable, Category = "Effect") FStudioEffectEnded OnFinished;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Effect") TObjectPtr<UStudioEffectData> Effect;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect") bool bAutoPlay = true;
	/** Gameplay radius in metres. The whole effect scales with it; 0 keeps the authored size. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect", meta = (ClampMin = 0)) float Radius = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect", meta = (ClampMin = 0, ClampMax = 5)) float Speed = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect") FLinearColor Tint = FLinearColor::White;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect", meta = (ClampMin = 0)) float Intensity = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect") EStudioEffectQuality Quality = EStudioEffectQuality::High;
	/** The light that shades smoke. The strongest directional light of the level when empty. */
	UPROPERTY(BlueprintReadWrite, Category = "Effect") TObjectPtr<UDirectionalLightComponent> KeyLight;
	/** Light that smoke catches from all around, as bright as it is to be seen on the screen. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect") FLinearColor Around = FLinearColor(0.02f, 0.02f, 0.025f);
	/** Shakes the camera of the first player, where the design says so. Off: the game asks CameraShake and does it itself. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Effect") bool bShakesCamera = false;
	/** What moves each outside place of the effect in this level. A game can use BindPoint and SetPoint instead. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Effect", meta = (GetKeyOptions = "GetPoints")) TMap<FName, TObjectPtr<AActor>> PointActors;
#if WITH_EDITORONLY_DATA
	/** The frame shown in the level editor, 30 for each second. -1 shows nothing. */
	UPROPERTY(EditAnywhere, Category = "Preview", meta = (ClampMin = -1)) float PreviewFrame = 0;
#endif

	UFUNCTION(BlueprintCallable, Category = "Effect") void SetEffect(UStudioEffectData* NewEffect);
	UFUNCTION(BlueprintCallable, Category = "Effect") void Play();
	/** Leaves the running phase and starts the next one. The way a flight becomes an impact. */
	UFUNCTION(BlueprintCallable, Category = "Effect") void Advance();
	/** Moves the effect to where something was hit and goes on with the next phase there. Up turns along the normal. */
	UFUNCTION(BlueprintCallable, Category = "Effect") void TriggerHit(FVector Point, FVector Normal);
	/**
	 * Sends the effect to a point during its travelling phase and hits there. It flies at the authored speed unless another
	 * is given; a travelling phase that plays once arrives when it ends. To chase something that moves, call it again with
	 * the new point. False when the effect has no phase that travels.
	 */
	UFUNCTION(BlueprintCallable, Category = "Effect") bool FlyTo(FVector Point, FVector Normal, float MetresPerSecond = 0);
	/**
	 * Follows a component, or one of its sockets or bones, until the effect is moved, stopped or attached elsewhere. False
	 * when there is no such socket.
	 */
	UFUNCTION(BlueprintCallable, Category = "Effect") bool AttachEffectTo(USceneComponent* Target, FName Socket = NAME_None);
	/**
	 * Lets a place outside the effect, such as one end of a line, follow a component or one of its sockets or bones. Every
	 * such place has to be bound or set before the effect can play. False when there is no such place or socket.
	 */
	UFUNCTION(BlueprintCallable, Category = "Effect") bool BindPoint(FName Point, USceneComponent* Target, FName Socket = NAME_None);
	/** Puts such a place somewhere. Call it every frame for one that moves. False when there is no such place. */
	UFUNCTION(BlueprintCallable, Category = "Effect") bool SetPoint(FName Point, FVector Location);
	/** Fades out what is on stage. */
	UFUNCTION(BlueprintCallable, Category = "Effect") void Cancel(float FadeSeconds = 0.15f);
	UFUNCTION(BlueprintCallable, Category = "Effect") void Stop();
	/** Ready to be used again by a pool: nothing on stage, nothing remembered. */
	UFUNCTION(BlueprintCallable, Category = "Effect") void ResetForPool();
	/**
	 * Offset in centimetres (x forward, y right, z up) and tilt in degrees for a camera at this place. The game decides
	 * whether to use it.
	 */
	UFUNCTION(BlueprintCallable, Category = "Effect") void CameraShake(FVector Eye, FVector& Offset, float& Roll) const;
	/**
	 * Shows one frame of the preview, where every looping phase runs its number of repeats. For timelines, tools and
	 * pictures. Called frame after frame it remembers where the effect was, like playing does.
	 */
	UFUNCTION(BlueprintCallable, Category = "Effect") void Seek(float Frame);
	/**
	 * For a time line that moves the effect: it shows how it is these seconds after its start, where its bones and places are by
	 * then, and does not play by itself. Below 0 it is over and nothing is seen.
	 */
	UFUNCTION(BlueprintCallable, Category = "Effect") void SetMoment(float Seconds);
	/** Goes on by some seconds. Called every frame while playing; tools that keep their own time can call it as well. */
	UFUNCTION(BlueprintCallable, Category = "Effect") void Step(float Seconds);
	/** Removes everything the effect has put into the level. It is built again when it is next shown. */
	UFUNCTION(BlueprintCallable, Category = "Effect") void Release();
	/** Why the effect cannot be shown, empty when it can. */
	UFUNCTION(BlueprintPure, Category = "Effect") FString GetProblem() const { return Problem; }
	UFUNCTION(BlueprintPure, Category = "Effect") bool IsPlaying() const { return bPlaying; }
	UFUNCTION(BlueprintPure, Category = "Effect") int32 GetPreviewFrames() const;
	/** The phases of the effect in their order. */
	UFUNCTION(BlueprintPure, Category = "Effect") TArray<FString> GetPhases() const;
	UFUNCTION(BlueprintPure, Category = "Effect") TArray<FString> GetMarkers() const;
	/** The places outside the effect that it needs before it can play. */
	UFUNCTION(BlueprintPure, Category = "Effect") TArray<FString> GetPoints() const;
	/** How many layers and lamps are to be seen right now. */
	UFUNCTION(BlueprintPure, Category = "Effect") int32 CountShown() const;

	virtual void BeginPlay() override;
	virtual void OnRegister() override;
	virtual void OnUnregister() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;
#if WITH_EDITOR
	virtual void PostEditChangeProperty(FPropertyChangedEvent& Event) override;
	virtual void OnUpdateTransform(EUpdateTransformFlags Flags, ETeleportType Teleport) override;
#endif

private:
	static constexpr int32 History = 128;

	struct FPart
	{
		int32 Phase = 0;
		int32 Draw = 0;
		TWeakObjectPtr<UStudioEffectLayer> Layer;
		TWeakObjectPtr<UMaterialInstanceDynamic> Material;
		TArray<TWeakObjectPtr<UPointLightComponent>> Lamps;
	};
	// A phase on stage: frames since it began, and since it was left, which is -1 while it runs.
	struct FRunning
	{
		int32 Index = 0;
		float Clock = 0;
		float Left = -1;
		int32 Id = 0;
	};
	// Where the effect was: seconds ago, and place, turn and size in the world.
	struct FMoment
	{
		float Age = 0;
		float Size = 1;
		FVector At = FVector::ZeroVector;
		FQuat Turn = FQuat::Identity;
	};
	// An outside place: what moves it, and where it was, with the way it had come by then, in centimetres.
	struct FSpot
	{
		float Age = 0;
		float Way = 0;
		FVector At = FVector::ZeroVector;
	};
	struct FOutside
	{
		float Step = 1;
		bool bBound = false;
		bool bFollows = false;
		TWeakObjectPtr<USceneComponent> Source;
		FName Socket;
		FVector At = FVector::ZeroVector;
		TArray<FSpot> Past;
	};
	struct FBetween
	{
		int32 A = 0;
		int32 B = 0;
		float F = 0;
		float Seconds = 0;
	};

	const FStudioEffectDraw& DrawOf(const FPart& Part) const;
	bool Build();
	/** `bFar`: only the sides of a clear body that turn away from the viewer. */
	void AddLayer(int32 Phase, int32 Index, bool bFar);
	void AddLamps(int32 Phase, int32 Index);
	void Enter(int32 Index, float Clock);
	void Fly(float Seconds);
	void Follow();
	/** `Frame` is the frame of the preview, or -1 while playing. */
	void Remember(float Seconds, float Frame = -1);
	FOutside* FindPoint(FName Point);
	bool IsBound(int32 Index);
	bool AllBound();
	void Track(FOutside& One, float Seconds) const;
	FSpot Previewed(const FStudioEffectPoint& Point, float Frame) const;
	void Show();
	void Shake();
	void ShowLamps(FPart& Part, const FRunning* State, bool bOn, const FBetween& At, float Power);
	void FindKey(FLinearColor& Way, FLinearColor& Colour, FLinearColor& Base);
	bool AtMoment(const FStudioEffectDraw& Draw, const FRunning& State, FBetween& Out) const;
	static float Value(const FStudioEffectDraw& Draw, const FBetween& At, int32 Row, int32 K);
	static bool Passed(float Before, float Now, float Frame, const FStudioEffectPhase& Phase);
	/** Where the preview is at a frame, in metres and Unreal's axes. */
	FVector Travelled(float Frame) const;
	float SizeNow() const;
	FVector Position() const;
	float Strength() const;
	float HistoryStep() const;

	UPROPERTY(Transient) TArray<TObjectPtr<USceneComponent>> Made;
	UPROPERTY(Transient) TArray<TObjectPtr<UMaterialInstanceDynamic>> Materials;
	UPROPERTY(Transient) TObjectPtr<UTexture2D> HistoryTexture;

	TArray<FPart> Parts;
	TArray<FRunning> Running;
	TArray<FMoment> Past;
	TArray<FOutside> Outside; // in the order of the header
	TArray<float> Spread; // how far each of them has been from the anchor, in centimetres
	FString Problem;
	FVector Anchor = FVector::ZeroVector; // where the layers stand; the shaders reckon from there
	FVector Offset = FVector::ZeroVector; // where the preview is on its way, in metres, before turning and scaling
	bool bPlaying = false;
	bool bBuilt = false;
	bool bSettled = false;
	float Sought = 0;
	float Timed = -1; // what a time line has set
	float Fading = -1;
	float FadeFrom = 0.15f;
	int32 NextId = 0;
	TWeakObjectPtr<USceneComponent> Hand;
	FName HandSocket;
	bool bHeld = false;
	bool bFlying = false;
	FVector Goal = FVector::ZeroVector;
	FVector GoalNormal = FVector::UpVector;
	float Pace = 0;
	TWeakObjectPtr<UDirectionalLightComponent> FoundSun;
	double Searched = -1000;
};

/** An effect that stands in a level by itself. */
UCLASS()
class ASSETSTUDIOVFX_API AStudioEffect : public AActor
{
	GENERATED_BODY()

public:
	AStudioEffect();
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Effect") TObjectPtr<UStudioEffectComponent> Player;
	/** The track of a time line: seconds since the effect began. Below 0 it is not to be seen. */
	UPROPERTY(EditAnywhere, Interp, BlueprintReadWrite, BlueprintSetter = SetMoment, Category = "Effect") float Moment = -1;
	UFUNCTION(BlueprintCallable, Category = "Effect") void SetMoment(float Seconds);
};

/** Lets the effects that want to shake the camera of a player. They add themselves. */
UCLASS()
class ASSETSTUDIOVFX_API UStudioEffectShake : public UCameraModifier
{
	GENERATED_BODY()

public:
	TArray<TWeakObjectPtr<const UStudioEffectComponent>> Effects;
	virtual bool ModifyCamera(float DeltaTime, FMinimalViewInfo& View) override;
};
