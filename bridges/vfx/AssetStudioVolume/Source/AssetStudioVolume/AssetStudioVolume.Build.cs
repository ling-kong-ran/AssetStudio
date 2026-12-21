using UnrealBuildTool;

public class AssetStudioVolume : ModuleRules
{
    public AssetStudioVolume(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "AssetStudioVFX" });
    }
}
