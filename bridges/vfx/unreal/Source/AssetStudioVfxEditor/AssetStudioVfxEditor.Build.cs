using UnrealBuildTool;

public class AssetStudioVfxEditor : ModuleRules
{
	public AssetStudioVfxEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PrivateDependencyModuleNames.AddRange(new[]
		{
			"Core", "CoreUObject", "Engine", "UnrealEd", "AssetStudioVfx", "AssetRegistry", "ImageWrapper", "Json", "JsonUtilities",
			"MeshDescription", "StaticMeshDescription", "MaterialEditor", "RenderCore", "RHI",
			"AssetStudioUi", "BlueprintGraph", "ImageCore", "Kismet", "LevelEditor", "Slate", "SlateCore", "UMG", "UMGEditor"
		});
	}
}
