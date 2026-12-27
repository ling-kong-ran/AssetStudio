#pragma once

#include "CoreMinimal.h"

class UMaterial;

/** The six materials every effect shares. They lie in the content of the plugin and are built when they are missing or old. */
struct FStudioEffectMaterials
{
	UMaterial* Glow = nullptr;
	UMaterial* Lit = nullptr;
	UMaterial* Clear = nullptr;
	UMaterial* Bend = nullptr;
	UMaterial* Volume = nullptr;
	UMaterial* Skin = nullptr;
	/** Why they could not be made, empty when all is well. */
	FString Problem;

	static FStudioEffectMaterials Get();
};
