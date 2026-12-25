#pragma once

#include "Components/BackgroundBlur.h"
#include "Components/Border.h"
#include "StudioLook.h"
#include "StudioBox.generated.h"

/** A border with a soft shadow, gradients in any direction and lines that may be different on every side. */
UCLASS(meta = (DisplayName = "Studio Box"))
class ASSETSTUDIOUI_API UStudioBox : public UBorder
{
	GENERATED_BODY()
public:
	UStudioBox();
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioSize Size;
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FStudioShadow Shadow;
	/** Picture of a line that is not the same on all sides. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") FSlateBrush Edge;

	/** Cuts what is in it off along its round corners. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Appearance") bool bClipRound = false;

	UFUNCTION(BlueprintCallable, Category = "Appearance") void SetShadow(const FStudioShadow& Value);
	UFUNCTION(BlueprintCallable, Category = "Appearance") void SetEdge(const FSlateBrush& Value);
	/** The brush as it was set, without the color of SetBrushColor. */
	const FSlateBrush& GetFill() const;

protected:
	virtual TSharedRef<SWidget> RebuildWidget() override;
};

/** A blur of what lies behind that grows with the screen, and whose corners are as round as its radius says. */
UCLASS(meta = (DisplayName = "Studio Blur"))
class ASSETSTUDIOUI_API UStudioBlur : public UBackgroundBlur
{
	GENERATED_BODY()
public:
	virtual void SynchronizeProperties() override;
	virtual void SetBlurStrength(float Value) override;
	virtual void SetCornerRadius(FVector4 Value) override;

private:
	void Bind();
	float Strength() const;
	FVector4 Corners() const;
};
