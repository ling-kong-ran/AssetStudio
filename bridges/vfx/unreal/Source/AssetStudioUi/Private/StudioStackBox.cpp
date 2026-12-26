#include "StudioStackBox.h"

#include "Components/Widget.h"
#include "Layout/ArrangedChildren.h"
#include "Layout/LayoutUtils.h"
#include "Widgets/SNullWidget.h"

namespace
{
	class SStudioStackBox : public SStackBox
	{
	public:
		EStudioJustify Justify = EStudioJustify::Start;

		virtual void OnArrangeChildren(const FGeometry& Geometry, FArrangedChildren& Arranged) const override
		{
			if (GetOrientation() == Orient_Horizontal) Arrange<Orient_Horizontal>(Geometry, Arranged);
			else Arrange<Orient_Vertical>(Geometry, Arranged);
		}

	private:
		struct FPart
		{
			const SBoxPanel::FSlot& Slot;
			/** Along the box, without its padding. */
			float Size;
			float Over = 0;

			void SetSize(float Wanted)
			{
				const float Most = Slot.GetMaxSize();
				Size = FMath::Max(Most > 0 ? FMath::Min(Wanted, Most) : Wanted, Slot.GetMinSize());
				Over = Size - Wanted;
			}
		};

		template <EOrientation Along>
		void Arrange(const FGeometry& Geometry, FArrangedChildren& Arranged) const
		{
			constexpr int32 Axis = Along == Orient_Horizontal ? 0 : 1;
			const FVector2f Place(Geometry.GetLocalSize());
			TArray<FPart, TInlineAllocator<16>> Parts;
			TArray<int32, TInlineAllocator<16>> Open;  // those that fill and have no size yet
			float Room = Place[Axis];
			for (int32 I = 0; I < Children.Num(); ++I)
			{
				const SBoxPanel::FSlot& Slot = Children[I];
				if (Slot.GetWidget()->GetVisibility() == EVisibility::Collapsed) continue;
				FPart& Part = Parts.Add_GetRef({Slot, 0});
				if (Slot.GetSizeRule() == FSizeParam::SizeRule_Auto) Part.SetSize(FVector2f(Slot.GetWidget()->GetDesiredSize())[Axis]);
				else Open.Add(Parts.Num() - 1);
				Room -= Part.Size + Slot.GetPadding().GetTotalSpaceAlong<Along>();
			}

			// The flexible lengths of CSS: everybody gets a share; those that are stopped by a limit keep to it, and the others share again.
			while (!Open.IsEmpty())
			{
				float Shares = 0, Over = 0;
				for (const int32 I : Open) Shares += Parts[I].Slot.GetSizeValue();
				for (const int32 I : Open)
				{
					Parts[I].SetSize(Shares > 0 ? FMath::Max(Room, 0.f) * Parts[I].Slot.GetSizeValue() / Shares : 0);
					Over += Parts[I].Over;
				}
				float Taken = 0;
				Open.RemoveAll([&](int32 I)
				{
					if (Over > 0 ? Parts[I].Over <= 0 : Over < 0 && Parts[I].Over >= 0) return false;
					Taken += Parts[I].Size;
					return true;
				});
				Room -= Taken;
			}

			const float Between = Justify == EStudioJustify::Between && Parts.Num() > 1 ? FMath::Max(Room, 0.f) / (Parts.Num() - 1) : 0;
			float At = Justify == EStudioJustify::Center ? Room / 2 : Justify == EStudioJustify::End ? Room : 0;
			for (const FPart& Part : Parts)
			{
				const FMargin Padding = LayoutPaddingWithFlow(GSlateFlowDirection, Part.Slot.GetPadding());
				const float Length = Part.Size + Padding.GetTotalSpaceAlong<Along>();
				FVector2f Cell = Place;
				Cell[Axis] = Length;
				const AlignmentArrangeResult Across = AlignChild<Orient_Horizontal>(GSlateFlowDirection, Cell.X, Part.Slot, Padding), Down = AlignChild<Orient_Vertical>(Cell.Y, Part.Slot, Padding);
				FVector2f Start(Across.Offset, Down.Offset);
				Start[Axis] += Along == Orient_Horizontal && GSlateFlowDirection == EFlowDirection::RightToLeft ? Place.X - At - Length : At;
				Arranged.AddWidget(Part.Slot.GetWidget()->GetVisibility(), Geometry.MakeChild(Part.Slot.GetWidget(), Start, FVector2f(Across.Size, Down.Size)));
				At += Length + Between;
			}
		}
	};
}

// ------------------------------------------------------------------------------------------------------------ slot
void UStudioStackBoxSlot::BuildSlot(SStackBox& Box)
{
	Box.AddSlot().Expose(Slot)[Content ? Content->TakeWidget() : SNullWidget::NullWidget];
	SynchronizeProperties();
}

void UStudioStackBoxSlot::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	if (!Slot) return;
	Slot->SetPadding(Padding);
	Slot->SetSizeParam(UWidget::ConvertSerializedSizeParamToRuntime(Size));
	Slot->SetMinSize(Least);
	Slot->SetMaxSize(Most);
	Slot->SetHorizontalAlignment(HorizontalAlignment);
	Slot->SetVerticalAlignment(VerticalAlignment);
}

void UStudioStackBoxSlot::ReleaseSlateResources(bool bReleaseChildren)
{
	Super::ReleaseSlateResources(bReleaseChildren);
	Slot = nullptr;
}

// ------------------------------------------------------------------------------------------------------------ box
TSharedRef<SWidget> UStudioStackBox::RebuildWidget()
{
	MyBox = SNew(SStudioStackBox);
	for (UPanelSlot* One : Slots)
	{
		One->Parent = this;
		OnSlotAdded(One);
	}
	return MyBox.ToSharedRef();
}

void UStudioStackBox::SynchronizeProperties()
{
	Super::SynchronizeProperties();
	if (!MyBox) return;
	static_cast<SStudioStackBox&>(*MyBox).Justify = Justify;
	MyBox->SetOrientation(Orientation);
	MyBox->Invalidate(EInvalidateWidgetReason::Layout);
}

void UStudioStackBox::ReleaseSlateResources(bool bReleaseChildren)
{
	Super::ReleaseSlateResources(bReleaseChildren);
	MyBox.Reset();
}

UClass* UStudioStackBox::GetSlotClass() const
{
	return UStudioStackBoxSlot::StaticClass();
}

void UStudioStackBox::OnSlotAdded(UPanelSlot* Added)
{
	if (MyBox) CastChecked<UStudioStackBoxSlot>(Added)->BuildSlot(*MyBox);
}

void UStudioStackBox::OnSlotRemoved(UPanelSlot* Removed)
{
	const TSharedPtr<SWidget> Widget = MyBox && Removed->Content ? Removed->Content->GetCachedWidget() : nullptr;
	if (Widget) MyBox->RemoveSlot(Widget.ToSharedRef());
}
