#include "StudioShownScreen.h"

#include "Camera/PlayerCameraManager.h"
#include "Components/SceneComponent.h"
#include "Engine/GameInstance.h"
#include "Engine/GameViewportClient.h"
#include "Engine/World.h"
#include "Framework/Application/SlateApplication.h"
#include "GameFramework/PlayerController.h"
#include "Layout/ArrangedChildren.h"
#include "Widgets/SCompoundWidget.h"

namespace
{
	/** Gives a screen the place of the picture, without the bars that a camera of another shape leaves. */
	class SStudioPicture : public SCompoundWidget
	{
	public:
		SLATE_BEGIN_ARGS(SStudioPicture) {}
			SLATE_DEFAULT_SLOT(FArguments, Content)
		SLATE_END_ARGS()

		TFunction<float()> Shape;

		void Construct(const FArguments& Args) { ChildSlot[Args._Content.Widget]; }

		virtual void OnArrangeChildren(const FGeometry& Geometry, FArrangedChildren& Arranged) const override
		{
			const TSharedRef<SWidget> Child = ChildSlot.GetWidget();
			if (!Arranged.Accepts(Child->GetVisibility())) return;
			const FVector2f Whole(Geometry.GetLocalSize());
			const float Wanted = Shape ? Shape() : 0;
			FVector2f Size = Whole;
			if (Wanted > 0 && Whole.X > Whole.Y * Wanted) Size.X = Whole.Y * Wanted;
			else if (Wanted > 0) Size.Y = Whole.X / Wanted;
			Arranged.AddWidget(Geometry.MakeChild(Child, (Whole - Size) / 2, Size, 1.f));
		}
	};
}

FStudioScreenPreview& FStudioScreenPreview::Get()
{
	static FStudioScreenPreview One;
	return One;
}

AStudioShownScreen::AStudioShownScreen()
{
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
}

void AStudioShownScreen::SetShown(bool bValue)
{
	bShown = bValue;
	if (bShown) Put();
	else Take();
}

void AStudioShownScreen::PostRegisterAllComponents()
{
	Super::PostRegisterAllComponents();
	if (bShown) Put();
}

void AStudioShownScreen::PostUnregisterAllComponents()
{
	Take();
	Super::PostUnregisterAllComponents();
}

#if WITH_EDITOR
void AStudioShownScreen::PostEditChangeProperty(FPropertyChangedEvent& Event)
{
	Super::PostEditChangeProperty(Event);
	Take();
	if (bShown) Put();
}
#endif

void AStudioShownScreen::Put()
{
	UWorld* World = GetWorld();
	const FStudioScreenPreview& Editor = FStudioScreenPreview::Get();
	if (Frame || !Screen || !World || IsTemplate() || !FSlateApplication::IsInitialized()) return;
	const bool bGame = World->IsGameWorld();
	UGameViewportClient* Client = bGame ? World->GetGameViewport() : nullptr;
	if (bGame ? !Client : !Editor.Add) return;
	UGameInstance* Game = World->GetGameInstance();
	Widget = Game ? CreateWidget<UUserWidget>(Game, Screen) : CreateWidget<UUserWidget>(World, Screen);
	if (!Widget) return;
	Widget->SetFlags(RF_Transient);
	const TSharedRef<SStudioPicture> Picture = SNew(SStudioPicture)[Widget->TakeWidget()];
	Frame = Picture;
	if (!bGame)
	{
		Picture->Shape = Editor.Shape;
		Picture->SetVisibility(EVisibility::HitTestInvisible); // the view below goes on taking the mouse
		Editor.Add(Picture, Order);
		return;
	}
	Picture->Shape = [Weak = TWeakObjectPtr<UWorld>(World)]() -> float
	{
		const APlayerController* Player = Weak.IsValid() ? Weak->GetFirstPlayerController() : nullptr;
		if (!Player || !Player->PlayerCameraManager) return 0;
		const FMinimalViewInfo& View = Player->PlayerCameraManager->GetCameraCacheView();
		return View.bConstrainAspectRatio ? View.AspectRatio : 0;
	};
	Picture->SetVisibility(EVisibility::SelfHitTestInvisible);
	Viewport = Client;
	Client->AddViewportWidgetContent(Picture, Order);
}

void AStudioShownScreen::Take()
{
	if (!Frame) return;
	const FStudioScreenPreview& Editor = FStudioScreenPreview::Get();
	if (Viewport.IsValid()) Viewport->RemoveViewportWidgetContent(Frame.ToSharedRef());
	else if (Editor.Remove) Editor.Remove(Frame.ToSharedRef());
	Frame.Reset();
	Widget = nullptr;
}
