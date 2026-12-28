#include "StudioEffectData.h"

#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Engine/VolumeTexture.h"
#include "Materials/MaterialInterface.h"
#include "TextureResource.h"
#if WITH_EDITORONLY_DATA
#include "EditorFramework/AssetImportData.h"
#endif

int32 UStudioEffectData::Place(const FString& Value, std::initializer_list<const TCHAR*> Known)
{
	int32 At = 0;
	for (const TCHAR* Name : Known)
	{
		if (Value == Name) return At;
		++At;
	}
	return INDEX_NONE;
}

int32 UStudioEffectData::TexelsOf(const FString& Type)
{
	const int32 At = Place(Type, { TEXT("instances"), TEXT("strips"), TEXT("volume"), TEXT("light"), TEXT("shake") });
	constexpr int32 Texels[] = { 3, 3, 7, 2, 2 };
	return At == INDEX_NONE ? 0 : Texels[At];
}

static FString Unknown(const TCHAR* What, const FString& Value, std::initializer_list<const TCHAR*> Known)
{
	if (UStudioEffectData::Place(Value, Known) != INDEX_NONE) return FString();
	TArray<FString> Names;
	for (const TCHAR* Name : Known) Names.Add(Name);
	return FString::Printf(TEXT("unknown %s '%s', known are %s"), What, *Value, *FString::Join(Names, TEXT(", ")));
}

FString UStudioEffectData::Problem() const
{
	if (Header.Version != 3) return FString::Printf(TEXT("the player does not know format %d"), Header.Version);
	if (!Glow || !Lit || !Clear || !Bend || !Volume || !Skin) return TEXT("a material is missing, import the effect again");
	for (const FStudioEffectPhase& Phase : Header.Phases)
	{
		for (const FStudioEffectDraw& Draw : Phase.Draws)
		{
			FString Wrong = Unknown(TEXT("type"), Draw.Type, { TEXT("instances"), TEXT("strips"), TEXT("volume"), TEXT("light"), TEXT("shake") });
			if (Wrong.IsEmpty() && Draw.IsGas())
				Wrong = Unknown(TEXT("field"), Draw.Field, { TEXT("recorded"), TEXT("ellipsoid"), TEXT("column"), TEXT("slab"), TEXT("torus") });
			if (Wrong.IsEmpty() && !Draw.IsGas() && !Draw.IsLight() && !Draw.IsShake())
			{
				Wrong = Unknown(TEXT("blend"), Draw.Look.Blend, { TEXT("add"), TEXT("mix"), TEXT("lit"), TEXT("refract") });
				if (Wrong.IsEmpty()) Wrong = Unknown(TEXT("colorBy"), Draw.Look.ColorBy, { TEXT("life"), TEXT("value"), TEXT("along"), TEXT("across"), TEXT("grazing") });
				const FStudioEffectLook& Look = Draw.Look;
				auto CheckMap = [&](const TCHAR* Field, const FString& Image, const TArray<float>& U, const TArray<float>& V)
				{
					if (!Wrong.IsEmpty() || (Image.IsEmpty() && U.IsEmpty() && V.IsEmpty())) return;
					if (U.Num() != 4 || V.Num() != 4 || U[3] == 0.f || (V[3] != 0.f && V[3] != 1.f)
						|| U.ContainsByPredicate([](float X) { return !FMath::IsFinite(X); })
						|| V.ContainsByPredicate([](float X) { return !FMath::IsFinite(X); }))
						Wrong = FString::Printf(TEXT("invalid %s UV transform"), Field);
					else if (Image.IsEmpty() || !Pictures.ContainsByPredicate([&](const FStudioEffectPixels& P) { return P.Name == Image; }))
						Wrong = FString::Printf(TEXT("missing %s texture %s"), Field, *Image);
				};
				CheckMap(TEXT("metalRough"), Look.MetalRough, Look.MetalRoughU, Look.MetalRoughV);
				CheckMap(TEXT("detailNormal"), Look.DetailNormal, Look.DetailNormalU, Look.DetailNormalV);
				CheckMap(TEXT("occlusion"), Look.Occlusion, Look.OcclusionU, Look.OcclusionV);
				if (Wrong.IsEmpty() && !Look.Occlusion.IsEmpty() && (Look.OcclusionU[3] < 0.f || Look.OcclusionU[3] > 1.f))
					Wrong = TEXT("occlusion strength must be between 0 and 1");
				if (Wrong.IsEmpty() && !Look.MetalRough.IsEmpty() && Look.MetalRoughU[3] != 1.f)
					Wrong = TEXT("metalRoughU[3] must be 1");
				if (Wrong.IsEmpty() && Draw.IsStrip()) Wrong = Unknown(TEXT("facing"), Draw.Facing, { TEXT("flat"), TEXT("camera") });
				if (Wrong.IsEmpty() && !Draw.IsStrip()) Wrong = Unknown(TEXT("facing"), Draw.Facing, { TEXT("none"), TEXT("camera"), TEXT("axis") });
			}
			if (!Wrong.IsEmpty()) return Draw.Layer + TEXT(": ") + Wrong;
		}
	}
	return FString();
}

UMaterialInterface* UStudioEffectData::MaterialOf(const FStudioEffectDraw& Draw) const
{
	if (Draw.IsGas()) return Draw.Skin > 0 ? Skin : Volume;
	if (Draw.IsClear()) return Clear;
	return Draw.Blends(TEXT("lit")) ? Lit : Draw.Blends(TEXT("refract")) ? Bend : Glow;
}

static UTexture2D* MakePicture(const FStudioEffectPixels& From, EPixelFormat Format, TextureFilter Filter, TextureAddress Address)
{
	UTexture2D* Made = UTexture2D::CreateTransient(From.Width, From.Height, Format);
	Made->SRGB = false;
	Made->Filter = Filter;
	Made->AddressX = Made->AddressY = Address;
	Made->NeverStream = true;
	Made->LODGroup = TEXTUREGROUP_Pixels2D;
	Made->CompressionSettings = Format == PF_A32B32G32R32F ? TC_HDR_F32 : TC_VectorDisplacementmap;
	FTexturePlatformData* Platform = Made->GetPlatformData();
	const int64 Texel = GPixelFormats[Format].BlockBytes;
	int64 At = 0;
	for (int32 Level = 0, Width = From.Width, Height = From.Height; At < From.Bytes.Num(); ++Level)
	{
		const int64 Size = Texel * Width * Height;
		if (Level == Platform->Mips.Num()) Platform->Mips.Add(new FTexture2DMipMap(Width, Height));
		FByteBulkData& Bulk = Platform->Mips[Level].BulkData;
		Bulk.Lock(LOCK_READ_WRITE);
		FMemory::Memcpy(Bulk.Realloc(Size), From.Bytes.GetData() + At, Size);
		Bulk.Unlock();
		At += Size;
		Width = FMath::Max(1, Width / 2);
		Height = FMath::Max(1, Height / 2);
	}
	Made->UpdateResource();
	return Made;
}

static UVolumeTexture* MakeVolume(const FStudioEffectPixels& From, int32 Frame)
{
	UVolumeTexture* Made = UVolumeTexture::CreateTransient(From.Width, From.Height, From.Depth, PF_R8G8B8A8);
	Made->SRGB = false;
	Made->Filter = TF_Bilinear;
	Made->NeverStream = true;
	const int64 Size = int64(4) * From.Width * From.Height * From.Depth;
	FByteBulkData& Bulk = Made->GetPlatformData()->Mips[0].BulkData;
	Bulk.Lock(LOCK_READ_WRITE);
	FMemory::Memcpy(Bulk.Realloc(Size), From.Bytes.GetData() + Frame * Size, Size);
	Bulk.Unlock();
	Made->UpdateResource();
	return Made;
}

// A game never needs the pixels again once the graphics card has them.
static void Spend(FStudioEffectPixels& From)
{
#if !WITH_EDITOR
	From.Bytes.Empty();
#endif
}

UTexture2D* UStudioEffectData::TableTexture()
{
	if (!TableMade)
	{
		TableMade = MakePicture(Table, PF_A32B32G32R32F, TF_Nearest, TA_Clamp);
		Spend(Table);
	}
	return TableMade;
}

UTexture2D* UStudioEffectData::PictureTexture(const FString& Name)
{
	if (const TObjectPtr<UTexture2D>* Made = PicturesMade.Find(Name)) return *Made;
	FStudioEffectPixels* From = Pictures.FindByPredicate([&](const FStudioEffectPixels& P) { return P.Name == Name; });
	if (!From) return nullptr;
	UTexture2D* Made = MakePicture(*From, PF_R8G8B8A8, TF_Trilinear, Name == TEXT("noise") ? TA_Wrap : TA_Clamp);
	Spend(*From);
	PicturesMade.Add(Name, Made);
	return Made;
}

UVolumeTexture* UStudioEffectData::LatticeTexture()
{
	if (!LatticeMade && Lattice.Width > 0)
	{
		LatticeMade = MakeVolume(Lattice, 0);
		Spend(Lattice);
	}
	return LatticeMade;
}

const TArray<TObjectPtr<UVolumeTexture>>& UStudioEffectData::GasFrames(const FString& Name)
{
	TArray<TObjectPtr<UVolumeTexture>>& Frames = GasByName.FindOrAdd(Name);
	if (Frames.Num() == 0)
	{
		FStudioEffectPixels* From = Recordings.FindByPredicate([&](const FStudioEffectPixels& P) { return P.Name == Name; });
		for (int32 Frame = 0; From && Frame < From->Frames; ++Frame) Frames.Add(MakeVolume(*From, Frame));
		GasMade.Append(Frames);
		if (From) Spend(*From);
	}
	return Frames;
}

void UStudioEffectData::Forget()
{
	TableMade = nullptr;
	PicturesMade.Empty();
	LatticeMade = nullptr;
	GasMade.Empty();
	GasByName.Empty();
}
