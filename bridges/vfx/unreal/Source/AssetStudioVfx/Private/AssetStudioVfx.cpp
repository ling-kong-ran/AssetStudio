#include "CoreMinimal.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "ShaderCore.h"

class FAssetStudioVfxModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		// The materials include these files. A packaged game has them compiled already and does not carry the folder.
		const FString Shaders = FPaths::Combine(IPluginManager::Get().FindPlugin(TEXT("AssetStudioVfx"))->GetBaseDir(), TEXT("Shaders"));
		if (FPaths::DirectoryExists(Shaders)) AddShaderSourceDirectoryMapping(TEXT("/Plugin/AssetStudioVfx"), Shaders);
	}
};

IMPLEMENT_MODULE(FAssetStudioVfxModule, AssetStudioVfx)
