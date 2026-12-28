#include "StudioEffectFactory.h"

#include "EditorFramework/AssetImportData.h"
#include "Engine/StaticMesh.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "JsonObjectConverter.h"
#include "Misc/FeedbackContext.h"
#include "Modules/ModuleManager.h"
#include "StaticMeshAttributes.h"
#include "StudioEffect.h"
#include "StudioEffectData.h"
#include "StudioEffectMaterials.h"
#include "UObject/Package.h"
#include "UObject/StrongObjectPtr.h"
#include "UObject/UObjectIterator.h"

namespace
{
	/** Unpacks one file. A damaged file stops the import with a message. */
	class FReader
	{
	public:
		FReader(UStudioEffectData* InData, const uint8* Buffer, const uint8* BufferEnd) : Data(InData)
		{
			const int64 Size = BufferEnd - Buffer;
			uint32 Length = 0;
			if (Size >= 8) FMemory::Memcpy(&Length, Buffer + 4, 4);
			if (Size < 8 || FMemory::Memcmp(Buffer, "AVX2", 4) != 0 || int64(Length) + 8 > Size)
			{
				Problem = TEXT("not a compiled effect");
				return;
			}
			const FUTF8ToTCHAR Json(reinterpret_cast<const ANSICHAR*>(Buffer + 8), Length);
			FStudioEffectHeader Header;
			FText Reason;
			if (!FJsonObjectConverter::JsonObjectStringToUStruct(FString(Json.Length(), Json.Get()), &Header, 0, 0, false, &Reason))
			{
				Problem = Reason.ToString();
				return;
			}
			if (Header.Version != 3)
			{
				Problem = FString::Printf(TEXT("the player does not know format %d"), Header.Version);
				return;
			}
			Data->Header = Header;
			Blocks = Buffer + 8 + Length;
			BlocksSize = Size - 8 - Length;
			if (BlocksSize != Header.Bytes) Problem = TEXT("the file is not complete");
		}

		FString Problem;

		void Read()
		{
			ReadTable();
			Data->Pictures.Reset();
			Data->Lattice = FStudioEffectPixels();
			for (const FStudioEffectBlock& Picture : Data->Header.Pictures)
			{
				if (Picture.Name == TEXT("lattice")) ReadLattice(Picture);
				else ReadPicture(Picture);
			}
			Data->Recordings.Reset();
			for (const FStudioEffectBlock& Recording : Data->Header.Recordings) ReadRecording(Recording);
			if (!Problem.IsEmpty()) return;
			TMap<FString, UStaticMesh*> Meshes;
			for (FStudioEffectPoint& Point : Data->Header.Points) Point.Way = TArray<float>(Floats.GetData() + Point.Rows * 4, Point.Frames * 4);
			for (FStudioEffectPhase& Phase : Data->Header.Phases)
			{
				for (FStudioEffectDraw& Draw : Phase.Draws)
				{
					ReadTrack(Draw);
					if (Draw.IsLight() || Draw.IsShake()) continue;
					FString Key = Draw.IsStrip() ? FString::Printf(TEXT("Strips_%d_%d"), Draw.Strips, Draw.Points)
						: Draw.IsGas() ? FString(TEXT("Box")) : FString::Printf(TEXT("Shape_%d"), Draw.Geometry);
					Key += FString::Printf(TEXT("_x%d"), Draw.Count);
					UStaticMesh*& Mesh = Meshes.FindOrAdd(Key);
					if (!Mesh) Mesh = MakeMesh(Key, Draw);
					Draw.Mesh = Mesh;
					Draw.Reach = Reach(Draw);
				}
			}
		}

	private:
		UStudioEffectData* Data;
		const uint8* Blocks = nullptr;
		int64 BlocksSize = 0;
		TArray<float> Floats;

		void Fail(const FString& Text)
		{
			if (Problem.IsEmpty()) Problem = Text;
		}

		void ReadTable()
		{
			int64 End = BlocksSize;
			for (const FStudioEffectBlock& Block : Data->Header.Pictures) End = FMath::Min<int64>(End, Block.At);
			for (const FStudioEffectBlock& Block : Data->Header.Recordings) End = FMath::Min<int64>(End, Block.At);
			constexpr int64 Row = UStudioEffectData::TableWidth * 16;
			const int32 Height = FMath::Max<int64>(1, (End + Row - 1) / Row);
			Data->Table = FStudioEffectPixels();
			Data->Table.Width = UStudioEffectData::TableWidth;
			Data->Table.Height = Height;
			Data->Table.Bytes.SetNumZeroed(Row * Height);
			FMemory::Memcpy(Data->Table.Bytes.GetData(), Blocks, End);
			Floats.SetNumUninitialized(Row * Height / 4);
			FMemory::Memcpy(Floats.GetData(), Data->Table.Bytes.GetData(), Row * Height);
		}

		// The pixels of a picture, the top row first.
		bool Decode(const FStudioEffectBlock& Block, TArray64<uint8>& Out, int32& Width, int32& Height)
		{
			IImageWrapperModule& Module = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
			const TSharedPtr<IImageWrapper> Image = Module.CreateImageWrapper(EImageFormat::PNG);
			if (int64(Block.At) + Block.Length > BlocksSize || !Image->SetCompressed(Blocks + Block.At, Block.Length) || !Image->GetRaw(ERGBFormat::RGBA, 8, Out))
			{
				Fail(FString::Printf(TEXT("damaged picture '%s'"), *Block.Name));
				return false;
			}
			Width = Image->GetWidth();
			Height = Image->GetHeight();
			return true;
		}

		void ReadPicture(const FStudioEffectBlock& Block)
		{
			TArray64<uint8> Pixels;
			int32 Width = 0, Height = 0;
			if (!Decode(Block, Pixels, Width, Height)) return;
			FStudioEffectPixels& Made = Data->Pictures.AddDefaulted_GetRef();
			Made.Name = Block.Name;
			Made.Width = Width;
			Made.Height = Height;
			Made.Bytes.Append(Pixels.GetData(), Pixels.Num());
			// Every smaller version is the average of the one before. The numbers are no colours, so nothing is bent.
			for (int64 At = 0; Width > 1 || Height > 1;)
			{
				const int32 W = FMath::Max(1, Width / 2), H = FMath::Max(1, Height / 2);
				const int64 Next = Made.Bytes.Num();
				Made.Bytes.AddUninitialized(int64(4) * W * H);
				const uint8* From = Made.Bytes.GetData() + At;
				uint8* To = Made.Bytes.GetData() + Next;
				for (int32 Y = 0; Y < H; ++Y)
					for (int32 X = 0; X < W; ++X)
						for (int32 C = 0; C < 4; ++C)
						{
							const int32 X0 = FMath::Min(2 * X, Width - 1), X1 = FMath::Min(2 * X + 1, Width - 1);
							const int32 Y0 = FMath::Min(2 * Y, Height - 1), Y1 = FMath::Min(2 * Y + 1, Height - 1);
							const auto Pixel = [&](int32 Px, int32 Py) { return int32(From[(int64(Py) * Width + Px) * 4 + C]); };
							To[(int64(Y) * W + X) * 4 + C] = uint8((Pixel(X0, Y0) + Pixel(X1, Y0) + Pixel(X0, Y1) + Pixel(X1, Y1) + 2) / 4);
						}
				At = Next;
				Width = W;
				Height = H;
			}
		}

		// 32 cells in each direction and four channels, packed as one grey picture.
		void ReadLattice(const FStudioEffectBlock& Block)
		{
			TArray64<uint8> Grey;
			int32 Width = 0, Height = 0;
			if (!Decode(Block, Grey, Width, Height)) return;
			if (Width != 1024 || Height != 128) return Fail(TEXT("the lattice has the wrong size"));
			FStudioEffectPixels& Made = Data->Lattice;
			Made.Width = Made.Height = Made.Depth = 32;
			Made.Frames = 1;
			Made.Bytes.SetNumUninitialized(32 * 32 * 32 * 4);
			for (int32 Z = 0; Z < 32; ++Z)
				for (int32 Y = 0; Y < 32; ++Y)
					for (int32 X = 0; X < 32; ++X)
						for (int32 C = 0; C < 4; ++C)
							Made.Bytes[((Z * 32 + Y) * 32 + X) * 4 + C] = Grey[int64(4) * ((Y + 32 * C) * 1024 + Z * 32 + X)];
		}

		// A line of the picture holds X within Z; frames lie below each other. One frame is a volume (X, Z, Y).
		void ReadRecording(const FStudioEffectBlock& Block)
		{
			TArray64<uint8> Pixels;
			int32 Width = 0, Height = 0;
			if (!Decode(Block, Pixels, Width, Height)) return;
			if (Block.Size.Num() != 3 || Width != Block.Size[0] * Block.Size[2] || Height != Block.Size[1] * Block.Frames)
				return Fail(FString::Printf(TEXT("gas recording '%s' has the wrong size"), *Block.Name));
			FStudioEffectPixels& Made = Data->Recordings.AddDefaulted_GetRef();
			Made.Name = Block.Name;
			Made.Width = Block.Size[0];
			Made.Height = Block.Size[2];
			Made.Depth = Block.Size[1];
			Made.Frames = Block.Frames;
			Made.Bytes.Append(Pixels.GetData(), Pixels.Num());
		}

		void ReadTrack(FStudioEffectDraw& Draw)
		{
			Draw.Track.Reset();
			if (Draw.IsLight() || Draw.IsShake()) Draw.Track.Append(Floats.GetData() + Draw.Rows * 4, Draw.Frames * Draw.Count * 8);
			if (!Draw.IsGas() || Draw.Gas.IsEmpty()) return;
			for (int32 Frame = 0; Frame < Draw.Frames; ++Frame) Draw.Track.Add(Floats[(Draw.Rows + Frame * Draw.Count * UStudioEffectData::TexelsOf(Draw.Type) + 3) * 4]);
		}

		// Every copy lies in the mesh with its number, so that a layer is one ordinary component.
		UStaticMesh* MakeMesh(const FString& Name, const FStudioEffectDraw& Draw)
		{
			TArray<FVector3f> At, Normals;
			TArray<FVector2f> Uvs;
			TArray<int32> Strip, Indices;
			if (Draw.IsStrip())
			{
				for (int32 S = 0; S < Draw.Strips; ++S)
					for (int32 Point = 0; Point < Draw.Points; ++Point)
					{
						const int32 K = At.Num();
						for (int32 Side = 0; Side < 2; ++Side)
						{
							At.Add(FVector3f(Side, Point, S));
							Normals.Add(FVector3f(0, 1, 0));
							Uvs.Add(FVector2f(Side, Point));
							Strip.Add(S);
						}
						if (Point > 0) Indices.Append({ K - 2, K, K - 1, K - 1, K, K + 1 });
					}
			}
			else if (Draw.IsGas())
			{
				for (int32 i = 0; i < 8; ++i)
				{
					At.Add(FVector3f((i & 1) - 0.5f, (i >> 1 & 1) - 0.5f, (i >> 2) - 0.5f));
					Normals.Add(FVector3f(0, 1, 0));
					Uvs.Add(FVector2f(0, 0));
				}
				// Its inside is what is drawn, so that a camera within the gas sees it as well.
				Indices = { 0, 3, 2, 0, 1, 3, 4, 7, 5, 4, 6, 7, 0, 6, 4, 0, 2, 6, 1, 7, 3, 1, 5, 7, 0, 5, 1, 0, 4, 5, 2, 7, 6, 2, 3, 7 };
			}
			else
			{
				const FStudioEffectGeometry& Shape = Data->Header.Geometries[Draw.Geometry];
				for (int32 i = 0; i < Shape.Vertices; ++i)
				{
					At.Add(FVector3f(Floats[Shape.Positions + i * 3], Floats[Shape.Positions + i * 3 + 1], Floats[Shape.Positions + i * 3 + 2]));
					Normals.Add(FVector3f(Floats[Shape.Normals + i * 3], Floats[Shape.Normals + i * 3 + 1], Floats[Shape.Normals + i * 3 + 2]));
					Uvs.Add(FVector2f(Floats[Shape.Uvs + i * 2], Floats[Shape.Uvs + i * 2 + 1]));
				}
				Indices.SetNumUninitialized(Shape.Count);
				FMemory::Memcpy(Indices.GetData(), Blocks + int64(Shape.Indices) * 4, int64(Shape.Count) * 4);
			}

			UStaticMesh* Mesh = NewObject<UStaticMesh>(Data, *Name, RF_Public);
			FMeshBuildSettings& Settings = Mesh->AddSourceModel().BuildSettings;
			Settings.bRecomputeNormals = false;
			Settings.bRecomputeTangents = false;
			Settings.bRemoveDegenerates = false;
			Settings.bGenerateLightmapUVs = false;
			Settings.bUseHighPrecisionTangentBasis = true;
			Settings.bUseFullPrecisionUVs = true;
			Settings.DistanceFieldResolutionScale = 0;
			FMeshDescription* Description = Mesh->CreateMeshDescription(0);
			FStaticMeshAttributes Attributes(*Description);
			Attributes.Register();
			TVertexAttributesRef<FVector3f> Positions = Attributes.GetVertexPositions();
			TVertexInstanceAttributesRef<FVector3f> InstanceNormals = Attributes.GetVertexInstanceNormals();
			TVertexInstanceAttributesRef<FVector3f> InstanceTangents = Attributes.GetVertexInstanceTangents();
			TVertexInstanceAttributesRef<float> InstanceSigns = Attributes.GetVertexInstanceBinormalSigns();
			TVertexInstanceAttributesRef<FVector2f> InstanceUvs = Attributes.GetVertexInstanceUVs();
			InstanceUvs.SetNumChannels(3);
			const FPolygonGroupID Group = Description->CreatePolygonGroup();
			Attributes.GetPolygonGroupMaterialSlotNames()[Group] = TEXT("Effect");
			for (int32 Copy = 0; Copy < Draw.Count; ++Copy)
			{
				TArray<FVertexInstanceID> Corners;
				Corners.Reserve(At.Num());
				for (int32 i = 0; i < At.Num(); ++i)
				{
					const FVertexID Vertex = Description->CreateVertex();
					Positions[Vertex] = At[i];
					const FVertexInstanceID Corner = Description->CreateVertexInstance(Vertex);
					const FVector3f Normal = Normals[i].GetSafeNormal(UE_SMALL_NUMBER, FVector3f(0, 1, 0));
					InstanceNormals[Corner] = Normal;
					InstanceTangents[Corner] = FVector3f::CrossProduct(Normal, FMath::Abs(Normal.X) < 0.9f ? FVector3f(1, 0, 0) : FVector3f(0, 1, 0)).GetSafeNormal();
					InstanceSigns[Corner] = 1;
					InstanceUvs.Set(Corner, 0, Uvs[i]);
					InstanceUvs.Set(Corner, 1, FVector2f(Copy % 1024, Copy / 1024));
					InstanceUvs.Set(Corner, 2, FVector2f(Strip.IsValidIndex(i) ? Strip[i] : i, 0));
					Corners.Add(Corner);
				}
				for (int32 i = 0; i + 2 < Indices.Num(); i += 3)
				{
					const int32 A = Indices[i], B = Indices[i + 1], C = Indices[i + 2];
					if (A != B && B != C && C != A) Description->CreateTriangle(Group, { Corners[A], Corners[B], Corners[C] });
				}
			}
			Mesh->CommitMeshDescription(0);
			Mesh->GetStaticMaterials().Add(FStaticMaterial(nullptr, TEXT("Effect"), TEXT("Effect")));
			Mesh->bGenerateMeshDistanceField = false;
			Mesh->Build(true);
			return Mesh;
		}

		FVector3f ThreeAt(int32 At) const { return FVector3f(Floats[At], Floats[At + 1], Floats[At + 2]); }

		float Reach(const FStudioEffectDraw& Draw) const
		{
			float Line = 0;
			if (Draw.IsStrip())
				for (int32 i = 0, N = Draw.Sets * Draw.Strips * Draw.Points; i < N; ++i)
				{
					const int32 At = (Draw.Lines + i * Draw.Texels) * 4;
					Line = FMath::Max(Line, ThreeAt(At).Length() + Floats[At + 3] / 2);
				}
			if (Draw.Rows < 0) return Line;
			float Shape = Draw.IsStrip() ? Line : Draw.IsGas() ? 0.87f : 0, Lift = 0;
			if (!Draw.IsStrip() && !Draw.IsGas())
			{
				const FStudioEffectGeometry& Geometry = Data->Header.Geometries[Draw.Geometry];
				for (int32 i = 0; i < Geometry.Vertices; ++i) Shape = FMath::Max(Shape, ThreeAt(Geometry.Positions + i * 3).Length());
				for (int32 i = 0; i < Geometry.Vertices * Geometry.PoseCount; ++i) Shape = FMath::Max(Shape, ThreeAt(Geometry.PoseBase * 4 + i * 8).Length());
				if (Draw.Relief)
					for (int32 i = 0; i < 64; ++i) Lift = FMath::Max(Lift, FMath::Abs(Floats[(Draw.Look.Lut + i) * 4 + 3]));
			}
			float Out = 0;
			const int32 Texels = UStudioEffectData::TexelsOf(Draw.Type);
			for (int32 i = 0, N = Draw.Frames * Draw.Count; i < N; ++i)
			{
				const int32 At = (Draw.Rows + i * Texels) * 4;
				if (Floats[At + 3] < 0) continue;
				const FVector3f Scale = ThreeAt(At + 8);
				Out = FMath::Max(Out, ThreeAt(At).Length() + Shape * Scale.GetAbsMax() + Lift * FMath::Abs(Scale.Y));
			}
			return Out;
		}
	};
}

UStudioEffectFactory::UStudioEffectFactory()
{
	SupportedClass = UStudioEffectData::StaticClass();
	bEditorImport = true;
	bCreateNew = false;
	Formats.Add(TEXT("studioeffect;AssetStudio effect"));
}

UObject* UStudioEffectFactory::FactoryCreateBinary(UClass* Class, UObject* Parent, FName Name, EObjectFlags Flags, UObject* Context, const TCHAR* Type,
	const uint8*& Buffer, const uint8* BufferEnd, FFeedbackContext* Warn)
{
	// Everything is made aside first: a damaged file must not leave a half changed effect behind.
	const FStudioEffectMaterials Materials = FStudioEffectMaterials::Get();
	const TStrongObjectPtr<UStudioEffectData> Kept(NewObject<UStudioEffectData>(GetTransientPackage(), Class));
	UStudioEffectData* Made = Kept.Get();
	Made->Glow = Materials.Glow;
	Made->Lit = Materials.Lit;
	Made->Clear = Materials.Clear;
	Made->Bend = Materials.Bend;
	Made->Volume = Materials.Volume;
	Made->Skin = Materials.Skin;
	FString Problem = Materials.Problem;
	if (Problem.IsEmpty())
	{
		FReader Reader(Made, Buffer, BufferEnd);
		if (Reader.Problem.IsEmpty()) Reader.Problem = Made->Problem();
		if (Reader.Problem.IsEmpty()) Reader.Read();
		Problem = Reader.Problem;
	}
	if (!Problem.IsEmpty())
	{
		Warn->Logf(ELogVerbosity::Error, TEXT("AssetStudio: %s: %s"), *GetCurrentFilename(), *Problem);
		return nullptr;
	}

	const auto Meshes = [](UObject* Of)
	{
		TArray<UObject*> Inside;
		GetObjectsWithOuter(Of, Inside, EGetObjectsFlags::None);
		return Inside.FilterByPredicate([](const UObject* Thing) { return Thing->IsA<UStaticMesh>(); });
	};
	constexpr ERenameFlags Quietly = REN_DontCreateRedirectors | REN_NonTransactional;
	UStudioEffectData* Data = FindObject<UStudioEffectData>(Parent, *Name.ToString());
	if (Data)
	{
		for (TObjectIterator<UStudioEffectComponent> It; It; ++It)
			if (It->Effect == Data) It->Release();
		Data->Forget();
		// The meshes of before make room for the new ones.
		for (UObject* Mesh : Meshes(Data)) Mesh->Rename(nullptr, GetTransientPackage(), Quietly);
	}
	else Data = NewObject<UStudioEffectData>(Parent, Class, Name, Flags);
	for (UObject* Mesh : Meshes(Made)) Mesh->Rename(nullptr, Data, Quietly);
	Data->Header = MoveTemp(Made->Header);
	Data->Table = MoveTemp(Made->Table);
	Data->Pictures = MoveTemp(Made->Pictures);
	Data->Lattice = MoveTemp(Made->Lattice);
	Data->Recordings = MoveTemp(Made->Recordings);
	Data->Glow = Made->Glow;
	Data->Lit = Made->Lit;
	Data->Clear = Made->Clear;
	Data->Bend = Made->Bend;
	Data->Volume = Made->Volume;
	Data->Skin = Made->Skin;
	if (!Data->AssetImportData) Data->AssetImportData = NewObject<UAssetImportData>(Data, TEXT("AssetImportData"));
	Data->AssetImportData->Update(GetCurrentFilename());
	Data->MarkPackageDirty();
	return Data;
}

bool UStudioEffectFactory::CanReimport(UObject* Object, TArray<FString>& OutFilenames)
{
	const UStudioEffectData* Data = Cast<UStudioEffectData>(Object);
	if (!Data || !Data->AssetImportData) return false;
	Data->AssetImportData->ExtractFilenames(OutFilenames);
	return true;
}

void UStudioEffectFactory::SetReimportPaths(UObject* Object, const TArray<FString>& NewPaths)
{
	UStudioEffectData* Data = Cast<UStudioEffectData>(Object);
	if (Data && Data->AssetImportData && NewPaths.Num() == 1) Data->AssetImportData->UpdateFilenameOnly(NewPaths[0]);
}

EReimportResult::Type UStudioEffectFactory::Reimport(UObject* Object)
{
	const UStudioEffectData* Data = Cast<UStudioEffectData>(Object);
	if (!Data || !Data->AssetImportData) return EReimportResult::Failed;
	bool bCancelled = false;
	const UObject* Made = ImportObject(Data->GetClass(), Data->GetOuter(), Data->GetFName(), RF_Public | RF_Standalone, Data->AssetImportData->GetFirstFilename(), nullptr, bCancelled);
	return bCancelled ? EReimportResult::Cancelled : Made ? EReimportResult::Succeeded : EReimportResult::Failed;
}

UStudioEffectActorFactory::UStudioEffectActorFactory()
{
	DisplayName = NSLOCTEXT("AssetStudio", "StudioEffect", "AssetStudio Effect");
	NewActorClass = AStudioEffect::StaticClass();
}

bool UStudioEffectActorFactory::CanCreateActorFrom(const FAssetData& Asset, FText& OutError)
{
	if (Asset.IsValid() && Asset.IsInstanceOf(UStudioEffectData::StaticClass())) return true;
	OutError = NSLOCTEXT("AssetStudio", "NoEffect", "An AssetStudio effect is needed.");
	return false;
}

void UStudioEffectActorFactory::PostSpawnActor(UObject* Asset, AActor* NewActor)
{
	Super::PostSpawnActor(Asset, NewActor);
	UStudioEffectComponent* Player = CastChecked<AStudioEffect>(NewActor)->Player;
	Player->Effect = CastChecked<UStudioEffectData>(Asset);
	// The game has to say first what moves the outside places.
	Player->bAutoPlay = Player->Effect->Header.Points.Num() == 0;
	// Something is to be seen at once; the first frames of an effect are often empty.
	Player->PreviewFrame = Player->GetPreviewFrames() / 3.f;
	Player->ReregisterComponent();
}

UObject* UStudioEffectActorFactory::GetAssetFromActorInstance(AActor* Actor)
{
	return CastChecked<AStudioEffect>(Actor)->Player->Effect;
}
