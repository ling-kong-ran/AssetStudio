using UnrealBuildTool;

public class AssetStudioVfx : ModuleRules
{
	public AssetStudioVfx(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
		PrivateDependencyModuleNames.AddRange(new[] { "Projects", "RenderCore", "RHI" });
	}
}
