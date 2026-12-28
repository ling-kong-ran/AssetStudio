#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "StudioEffectData.generated.h"

class UMaterialInterface;
class UStaticMesh;
class UTexture2D;
class UVolumeTexture;

// The header of a compiled effect (core_daemon/vfx/compile.py). The names are those of its JSON.

USTRUCT()
struct FStudioEffectMarker
{
	GENERATED_BODY()
	UPROPERTY() FString Name;
	UPROPERTY() FString Phase;
	UPROPERTY() float Frame = 0;
};

/** A place outside the effect that the game moves. */
USTRUCT()
struct FStudioEffectPoint
{
	GENERATED_BODY()
	UPROPERTY() FString Name;
	UPROPERTY() float Memory = 0;
	UPROPERTY() int32 Rows = 0;
	UPROPERTY() int32 Frames = 0;
	/** Its preview, worked out by the importer: place and the way come so far, for each frame. */
	UPROPERTY() TArray<float> Way;
};

USTRUCT()
struct FStudioEffectBlock
{
	GENERATED_BODY()
	UPROPERTY() FString Name;
	UPROPERTY() int32 At = 0;
	UPROPERTY() int32 Length = 0;
	UPROPERTY() int32 Frames = 0;
	UPROPERTY() TArray<int32> Size;
};

USTRUCT()
struct FStudioEffectGeometry
{
	GENERATED_BODY()
	UPROPERTY() int32 Vertices = 0;
	UPROPERTY() int32 PoseBase = 0;
	UPROPERTY() int32 PoseCount = 0;
	UPROPERTY() int32 Positions = 0;
	UPROPERTY() int32 Normals = 0;
	UPROPERTY() int32 Uvs = 0;
	UPROPERTY() int32 Indices = 0;
	UPROPERTY() int32 Count = 0;
};

USTRUCT()
struct FStudioEffectLook
{
	GENERATED_BODY()
	UPROPERTY() FString Blend;
	UPROPERTY() FString ColorBy;
	UPROPERTY() FString Mask;
	UPROPERTY() FString MetalRough;
	UPROPERTY() TArray<float> MetalRoughU;
	UPROPERTY() TArray<float> MetalRoughV;
	UPROPERTY() FString DetailNormal;
	UPROPERTY() TArray<float> DetailNormalU;
	UPROPERTY() TArray<float> DetailNormalV;
	UPROPERTY() FString Occlusion;
	UPROPERTY() TArray<float> OcclusionU;
	UPROPERTY() TArray<float> OcclusionV;
	UPROPERTY() int32 Lut = 0;
	UPROPERTY() int32 Mapping = 0;
	UPROPERTY() bool Rgba = false;
	UPROPERTY() float Edge = 0;
	UPROPERTY() float Rim = 0;
	UPROPERTY() float Roughness = 0;
	UPROPERTY() float Metallic = 0;
	UPROPERTY() float Clear = 0;
	UPROPERTY() float Bump = 0;
	UPROPERTY() int32 Response = 0;
	UPROPERTY() float Amount = 0;
	UPROPERTY() float Warp = 0;
	UPROPERTY() TArray<float> Noise;
	UPROPERTY() TArray<float> Scale;
	UPROPERTY() TArray<float> Flow;
	UPROPERTY() TArray<float> Sheet;
};

USTRUCT()
struct FStudioEffectDraw
{
	GENERATED_BODY()
	UPROPERTY() FString Layer;
	UPROPERTY() FString Type;
	UPROPERTY() FString Facing;
	UPROPERTY() FString Field;
	UPROPERTY() FString Gas;
	UPROPERTY() int32 Order = 0;
	UPROPERTY() int32 First = 0;
	UPROPERTY() int32 Frames = 0;
	UPROPERTY() int32 Count = 0;
	UPROPERTY() int32 Rows = 0;
	UPROPERTY() int32 Length = 0;
	UPROPERTY() int32 Geometry = 0;
	UPROPERTY() int32 Lines = 0;
	UPROPERTY() int32 Sets = 0;
	UPROPERTY() int32 Strips = 0;
	UPROPERTY() int32 Points = 0;
	UPROPERTY() int32 Texels = 0;
	UPROPERTY() int32 Hold = 0;
	UPROPERTY() int32 Ramp = 0;
	UPROPERTY() bool Attached = false;
	UPROPERTY() bool Body = false;
	UPROPERTY() bool Curved = false;
	UPROPERTY() bool Relief = false;
	UPROPERTY() bool Shadows = false;
	UPROPERTY() float Param = 0;
	UPROPERTY() float Skin = 0;
	UPROPERTY() float Detail = 0;
	UPROPERTY() float DetailScale = 0;
	UPROPERTY() float Chord = 0;
	UPROPERTY() float Metres = 0;
	UPROPERTY() float Tile = 0;
	UPROPERTY() TArray<int32> Held;
	UPROPERTY() TArray<float> Normal;
	UPROPERTY() TArray<float> Drift;
	UPROPERTY() FStudioEffectLook Look;

	// Worked out by the importer.
	/** Metres from the origin of the effect to the farthest thing this layer draws. */
	UPROPERTY() float Reach = 0;
	/** The rows that are read by the processor: lamps, shaking, and the time of a gas recording. */
	UPROPERTY() TArray<float> Track;
	UPROPERTY() TObjectPtr<UStaticMesh> Mesh;

	bool IsGas() const { return Type == TEXT("volume"); }
	bool IsLight() const { return Type == TEXT("light"); }
	bool IsShake() const { return Type == TEXT("shake"); }
	bool IsStrip() const { return Type == TEXT("strips"); }
	bool Blends(const TCHAR* How) const { return !IsGas() && Look.Blend == How; }
	bool IsClear() const { return Blends(TEXT("lit")) && Look.Clear > 0; }
};

USTRUCT()
struct FStudioEffectPhase
{
	GENERATED_BODY()
	UPROPERTY() FString Id;
	UPROPERTY() int32 Frames = 0;
	UPROPERTY() int32 Repeats = 0;
	UPROPERTY() int32 Tail = 0;
	UPROPERTY() bool Loop = false;
	UPROPERTY() float Fade = 0;
	UPROPERTY() TArray<float> Travel;
	UPROPERTY() TArray<FStudioEffectDraw> Draws;
};

USTRUCT()
struct FStudioEffectHeader
{
	GENERATED_BODY()
	UPROPERTY() int32 Version = 0;
	UPROPERTY() int32 Fps = 0;
	UPROPERTY() int32 Total = 0;
	/** The length of what follows the header in the file. */
	UPROPERTY() int32 Bytes = 0;
	UPROPERTY() float Radius = 0;
	UPROPERTY() float Memory = 0;
	UPROPERTY() FString Name;
	UPROPERTY() FString Licence;
	UPROPERTY() TArray<FStudioEffectMarker> Markers;
	UPROPERTY() TArray<FStudioEffectPoint> Points;
	UPROPERTY() TArray<FStudioEffectPhase> Phases;
	UPROPERTY() TArray<FStudioEffectGeometry> Geometries;
	UPROPERTY() TArray<FStudioEffectBlock> Pictures;
	UPROPERTY() TArray<FStudioEffectBlock> Recordings;
};

/** Pixels as they go to the graphics card. A picture has all its smaller versions behind it, a volume has all its frames. */
USTRUCT()
struct FStudioEffectPixels
{
	GENERATED_BODY()
	UPROPERTY() FString Name;
	UPROPERTY() int32 Width = 0;
	UPROPERTY() int32 Height = 0;
	UPROPERTY() int32 Depth = 0;
	UPROPERTY() int32 Frames = 0;
	UPROPERTY() TArray<uint8> Bytes;
};

/** A compiled effect as the importer unpacked it: the tables, pictures and meshes every copy of the effect shares. */
UCLASS(BlueprintType)
class ASSETSTUDIOVFX_API UStudioEffectData : public UObject
{
	GENERATED_BODY()

public:
	static constexpr int32 TableWidth = 2048;

	UPROPERTY() FStudioEffectHeader Header;
	/** Four floats to a texel. */
	UPROPERTY() FStudioEffectPixels Table;
	UPROPERTY() TArray<FStudioEffectPixels> Pictures;
	UPROPERTY() FStudioEffectPixels Lattice;
	UPROPERTY() TArray<FStudioEffectPixels> Recordings;

	UPROPERTY(VisibleAnywhere, Category = "Materials") TObjectPtr<UMaterialInterface> Glow;
	UPROPERTY(VisibleAnywhere, Category = "Materials") TObjectPtr<UMaterialInterface> Lit;
	UPROPERTY(VisibleAnywhere, Category = "Materials") TObjectPtr<UMaterialInterface> Clear;
	UPROPERTY(VisibleAnywhere, Category = "Materials") TObjectPtr<UMaterialInterface> Bend;
	UPROPERTY(VisibleAnywhere, Category = "Materials") TObjectPtr<UMaterialInterface> Volume;
	UPROPERTY(VisibleAnywhere, Category = "Materials") TObjectPtr<UMaterialInterface> Skin;

#if WITH_EDITORONLY_DATA
	UPROPERTY(VisibleAnywhere, Instanced, Category = "Import") TObjectPtr<class UAssetImportData> AssetImportData;
#endif

	/** Why the effect cannot be shown, empty when it can. */
	FString Problem() const;
	/** The material a layer is drawn with. */
	UMaterialInterface* MaterialOf(const FStudioEffectDraw& Draw) const;
	UTexture2D* TableTexture();
	UTexture2D* PictureTexture(const FString& Name);
	UVolumeTexture* LatticeTexture();
	const TArray<TObjectPtr<UVolumeTexture>>& GasFrames(const FString& Name);
	/** Lets go of everything made from the pixels, after they have changed. */
	void Forget();

	static int32 TexelsOf(const FString& Type);
	/** Where a value stands in a list, INDEX_NONE when it is unknown. `Problem` has refused such an effect before. */
	static int32 Place(const FString& Value, std::initializer_list<const TCHAR*> Known);

private:
	UPROPERTY(Transient) TObjectPtr<UTexture2D> TableMade;
	UPROPERTY(Transient) TMap<FString, TObjectPtr<UTexture2D>> PicturesMade;
	UPROPERTY(Transient) TObjectPtr<UVolumeTexture> LatticeMade;
	UPROPERTY(Transient) TArray<TObjectPtr<UVolumeTexture>> GasMade;
	TMap<FString, TArray<TObjectPtr<UVolumeTexture>>> GasByName;
};
