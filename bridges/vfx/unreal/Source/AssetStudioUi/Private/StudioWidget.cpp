#include "StudioWidget.h"

#include "Blueprint/WidgetTree.h"
#include "Components/PanelSlot.h"
#include "Framework/Application/SlateApplication.h"
#include "Internationalization/TextLocalizationManager.h"
#include "Layout/WidgetPath.h"
#include "Widgets/SCompoundWidget.h"

DEFINE_LOG_CATEGORY_STATIC(LogStudioUi, Log, All);

// ------------------------------------------------------------------------------------------------------------ parts
UWidget* UStudioWidget::Find(const UUserWidget& Within, const FString& Path)
{
	FString First, Rest;
	const bool bDeeper = Path.Split(TEXT("/"), &First, &Rest);
	UWidget* Widget = Within.WidgetTree ? Within.WidgetTree->FindWidget(FName(bDeeper ? First : Path)) : nullptr;
	if (!bDeeper) return Widget;
	const UUserWidget* Part = Cast<UUserWidget>(Widget);
	return Part ? Find(*Part, Rest) : nullptr;
}

UUserWidget* UStudioWidget::ScreenOf(const UWidget& Widget)
{
	UUserWidget* Last = nullptr;
	for (UObject* Outer = Widget.GetOuter(); Outer && !Cast<UStudioScreen>(Last); Outer = Outer->GetOuter())
	{
		if (UUserWidget* Around = Cast<UUserWidget>(Outer)) Last = Around;
	}
	return Last;
}

UWidget* UStudioWidget::FindWidget(const FString& Path) const
{
	return Find(*this, Path);
}

FBox2D UStudioWidget::RectOf(const FString& Path) const
{
	FBox2D Out(ForceInit);
	const UWidget* Widget = FindWidget(Path);
	if (!Widget) return Out;
	const FGeometry& There = Widget->GetCachedGeometry();
	const FVector2D Size(There.GetLocalSize()), Start(GetCachedGeometry().LocalToAbsolute(FVector2D::ZeroVector));
	for (const FVector2D& Corner : {FVector2D::ZeroVector, FVector2D(Size.X, 0), FVector2D(0, Size.Y), Size}) Out += FVector2D(There.LocalToAbsolute(Corner)) - Start;
	return Out;
}

bool UStudioWidget::Initialize()
{
	const bool bDone = Super::Initialize();
	if (bDone) Apply(true);
	return bDone;
}

void UStudioWidget::SynchronizeProperties()
{
	Super::SynchronizeProperties();
#if WITH_EDITOR
	if (IsDesignTime()) Apply(true);  // a variable was changed in the designer
#endif
}

bool UStudioWidget::Copy(const FProperty& From, const UObject& Source, const FProperty& To, UObject& Target)
{
	const FBoolProperty *FromFlag = CastField<FBoolProperty>(&From), *ToFlag = CastField<FBoolProperty>(&To);
	const FNumericProperty *FromNumber = CastField<FNumericProperty>(&From), *ToNumber = CastField<FNumericProperty>(&To);
	const void* Value = From.ContainerPtrToValuePtr<void>(&Source);
	void* Place = To.ContainerPtrToValuePtr<void>(&Target);
	if (FromFlag && ToFlag) ToFlag->SetPropertyValue_InContainer(&Target, FromFlag->GetPropertyValue_InContainer(&Source));  // each has bits of its own
	else if (FromNumber && ToNumber && FromNumber->IsFloatingPoint() && ToNumber->IsFloatingPoint()) ToNumber->SetFloatingPointPropertyValue(Place, FromNumber->GetFloatingPointPropertyValue(Value));
	else if (From.SameType(&To)) To.CopyCompleteValue(Place, Value);
	else return false;
	return true;
}

void UStudioWidget::ApplySettings()
{
	Apply(false);
}

void UStudioWidget::Apply(bool bAll)
{
	TSet<UObject*> Changed;
	for (const FStudioSetting& Setting : GetClass()->GetDefaultObject<UStudioWidget>()->Settings)
	{
		UWidget* Widget = FindWidget(Setting.Widget);
		UObject* Target = !Widget ? nullptr : Setting.bSlot ? static_cast<UObject*>(Widget->Slot) : Widget;
		const FProperty* From = GetClass()->FindPropertyByName(Setting.Variable);
		const FProperty* To = Target ? Target->GetClass()->FindPropertyByName(Setting.Property) : nullptr;
		FString Value;
		if (From) From->ExportTextItem_InContainer(Value, this, nullptr, nullptr, PPF_None);
		// A value that is the same as before leaves what a person did to the widget meanwhile.
		const FString* Before = Applied.Find(Setting.Variable);
		if (!bAll && Before && *Before == Value) continue;
		if (!From || !To || !Copy(*From, *this, *To, *Target))
		{
			UE_LOG(LogStudioUi, Warning, TEXT("%s: %s does not fit %s of %s."), *GetName(), *Setting.Variable.ToString(), *Setting.Property.ToString(), *Setting.Widget);
			continue;
		}
		Applied.Add(Setting.Variable, MoveTemp(Value));
		Changed.Add(Target);
	}
	for (UObject* Target : Changed)
	{
		if (UStudioWidget* Part = Cast<UStudioWidget>(Target)) Part->ApplySettings();
		if (UWidget* Widget = Cast<UWidget>(Target)) { if (Widget->GetCachedWidget()) Widget->SynchronizeProperties(); }
		else if (UPanelSlot* PanelSlot = Cast<UPanelSlot>(Target)) PanelSlot->SynchronizeProperties();
	}
}

void UStudioTexts::Register()
{
	if (bRegistered) return;
	bRegistered = true;
	FTextLocalizationManager::Get().RegisterPolyglotTextData(Texts);
}

// ------------------------------------------------------------------------------------------------------------ screens
namespace
{
	/** Lays the screen out in the size it was drawn for that comes nearest, and scales it to its place. */
	class SStudioPage : public SCompoundWidget
	{
	public:
		SLATE_BEGIN_ARGS(SStudioPage) {}
			SLATE_DEFAULT_SLOT(FArguments, Content)
		SLATE_END_ARGS()

		TWeakObjectPtr<const UStudioScreen> Owner;

		void Construct(const FArguments& Args)
		{
			bHasRelativeLayoutScale = true;
			ChildSlot[Args._Content.Widget];
		}

		virtual void OnArrangeChildren(const FGeometry& Geometry, FArrangedChildren& Arranged) const override
		{
			const float Now = ScaleFor(FVector2f(Geometry.GetLocalSize()));
			if (!FMath::IsNearlyEqual(Now, Scale))
			{
				Scale = Now;
				const_cast<SStudioPage*>(this)->Invalidate(EInvalidateWidgetReason::Prepass);
			}
			const TSharedRef<SWidget> Child = ChildSlot.GetWidget();
			if (Arranged.Accepts(Child->GetVisibility())) Arranged.AddWidget(Geometry.MakeChild(Child, FVector2f::ZeroVector, FVector2f(Geometry.GetLocalSize()) / Scale, Scale));
		}

		virtual float GetRelativeLayoutScale(int32, float) const override { return Scale; }
		virtual FVector2D ComputeDesiredSize(float) const override { return ChildSlot.GetWidget()->GetDesiredSize() * Scale; }

	private:
		mutable float Scale = 1;

		float ScaleFor(FVector2f Place) const
		{
			const UStudioScreen* Screen = Owner.Get();
			if (!Screen || !Screen->bScaled || Screen->Sizes.IsEmpty() || Place.X <= 0 || Place.Y <= 0) return 1;
			const auto Off = [&](const FVector2D& Size) { return FMath::Abs(FMath::Loge(Place.X * Size.Y / (Place.Y * Size.X))); };
			FVector2D Best = Screen->Sizes[0];
			for (const FVector2D& Size : Screen->Sizes) if (Off(Size) < Off(Best)) Best = Size;
			return FMath::Min(Place.X / Best.X, Place.Y / Best.Y);
		}
	};

	/** Seen and in use, like everything around it. */
	bool CanHaveFocus(const TSharedPtr<SWidget>& Widget)
	{
		FWidgetPath Path;
		if (!Widget || !Widget->SupportsKeyboardFocus() || !FSlateApplication::Get().GeneratePathToWidgetUnchecked(Widget.ToSharedRef(), Path)) return false;
		for (int32 I = 0; I < Path.Widgets.Num(); ++I) if (!Path.Widgets[I].Widget->IsEnabled()) return false;
		return true;
	}
}

bool UStudioScreen::Initialize()
{
	if (Texts) Texts->Register();
	return Super::Initialize();
}

TSharedRef<SWidget> UStudioScreen::RebuildWidget()
{
	const TSharedRef<SStudioPage> Page = SNew(SStudioPage)[Super::RebuildWidget()];
	Page->Owner = this;
	return Page;
}

FNavigationReply UStudioScreen::NativeOnNavigation(const FGeometry& Geometry, const FNavigationEvent& Event, const FNavigationReply& Otherwise)
{
	const auto Shown = [this](const FString& Path)
	{
		const UWidget* Widget = FindWidget(Path);
		return Widget ? Widget->GetCachedWidget() : TSharedPtr<SWidget>();
	};
	for (const FStudioLink& Link : Links)
	{
		if (Link.Way != Event.GetNavigationType()) continue;
		const TSharedPtr<SWidget> From = Shown(Link.From), To = Shown(Link.To);
		if (!From || !(From->HasUserFocus(Event.GetUserIndex()) || From->HasUserFocusedDescendants(Event.GetUserIndex()))) continue;
		if (CanHaveFocus(To)) return FNavigationReply::Explicit(To);
	}
	return Super::NativeOnNavigation(Geometry, Event, Otherwise);
}

void UStudioScreen::NativeConstruct()
{
	for (const FStudioLink& Link : Links)
	{
		if (!FindWidget(Link.From) || !FindWidget(Link.To)) UE_LOG(LogStudioUi, Warning, TEXT("%s: the way from %s to %s leads nowhere."), *GetName(), *Link.From, *Link.To);
	}
	Super::NativeConstruct();
	if (FirstFocus.IsEmpty()) return;
	UWidget* First = FindWidget(FirstFocus);
	if (!First)
	{
		UE_LOG(LogStudioUi, Warning, TEXT("%s: %s, which should have the focus first, is not there."), *GetName(), *FirstFocus);
		return;
	}
	if (APlayerController* Player = GetOwningPlayer()) First->SetUserFocus(Player);
}
