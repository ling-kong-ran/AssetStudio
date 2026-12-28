#include "StudioEffectMaterials.h"

#include "AssetRegistry/AssetRegistryModule.h"
#include "Engine/Texture.h"
#include "MaterialEditingLibrary.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpressionAppendVector.h"
#include "Materials/MaterialExpressionConstant.h"
#include "Materials/MaterialExpressionConstant3Vector.h"
#include "Materials/MaterialExpressionCustom.h"
#include "Materials/MaterialExpressionEyeAdaptationInverse.h"
#include "Materials/MaterialExpressionPixelDepth.h"
#include "Materials/MaterialExpressionPreSkinnedPosition.h"
#include "Materials/MaterialExpressionSceneColor.h"
#include "Materials/MaterialExpressionSceneDepth.h"
#include "Materials/MaterialExpressionTextureCoordinate.h"
#include "Materials/MaterialExpressionTextureObjectParameter.h"
#include "Materials/MaterialExpressionVectorParameter.h"
#include "Materials/MaterialExpressionVertexInterpolator.h"
#include "Materials/MaterialExpressionVertexNormalWS.h"
#include "Misc/PackageName.h"
#include "StudioEffectParameters.h"
#include "UObject/Package.h"
#include "UObject/SavePackage.h"

namespace P = StudioEffectParameters;

namespace
{
	const TCHAR* const Common = TEXT("av_common(Rows, Steady, Looks, Moment, State, Tint, Turned, Placed);\n");
	const TCHAR* const FromEye = TEXT("float3 from_eye = GetTranslatedWorldPosition(Parameters) - ResolvedView.TranslatedWorldCameraOrigin;\n");
	// The mesh has neither turn nor size of its own, so a corner lies as far from the middle in the world as in the mesh.
	const TCHAR* const Eye = TEXT("float3 eye = Local - (GetTranslatedWorldPosition(Parameters) - ResolvedView.TranslatedWorldCameraOrigin);\n");

	const TCHAR* const SurfaceVertex = TEXT(R"(
av_shape(Kinds, Lines, More, Axis, Held, Rope, Clear, Sheet);
FAvCorner corner;
corner.at = Local;
corner.normal = Up;
corner.uv = Uv;
corner.copy = AV_INT(Copy.x) + 1024 * AV_INT(Copy.y);
corner.strip = AV_INT(Strip.x);
FAvMade made = av_make(Data, History, Mask, MaskSampler, av_lens(eye), corner);
Shown = made.state;
UvSoft = float3(made.uv, made.softness);
Facing = made.normal;
return av_to_world(made.spot) - Local;
)");

	const TCHAR* const SurfaceSeen = TEXT(R"(
av_shape(Kinds, 0.0, 0.0, 0.0, 0.0, Rope, Clear, Sheet);
av_look(Channel, ScaleFlow, Sheet, Wear, Clear);
FAvSeen seen = av_see(Data, History, Mask, MaskSampler, Noise, NoiseSampler, Shown, UvSoft, Facing, from_eye, SceneZ, PixelZ);
)");

	// Layers that shine or cover: premultiplied, so that both kinds blend in one state.
	const TCHAR* const Glow = TEXT(R"(
Cover = Sheet.w > 0.5 ? seen.alpha : 0.0;
return seen.pigment * av_paint(Data, History, seen.pattern.x * seen.pattern.y, Shown.x, Shown.y, UvSoft.x, seen.away) * av_power(seen) * seen.alpha * Shows;
)");

	// What is shaded by the lights of the level.
	const TCHAR* const Body = TEXT(R"(
float there = (AV_ON(av_rgba) ? seen.pattern.z : smoothstep(0.25, 0.5, seen.pattern.z)) * seen.pattern.y * seen.state.y * Shown.z;
// Bodies know their inside from their outside; what is laid out anew every frame shows the side that is seen.
bool body = !AV_ON(av_strips) && AV_INT(av_facing) == 0;
bool front = body ? Parameters.TwoSidedSign > 0.0 && Clear.z < 0.5 : dot(seen.normal, seen.to_eye) >= 0.0;
float4 finish = av_material_response(Data, History, seen.pattern.x, seen.pigment);
finish.yz *= av_material_factors(Data, History, MetalRough, MetalRoughSampler, MetalRoughU, MetalRoughV, seen.warped, Shown.x);
av_bumped(Data, History, Mask, MaskSampler, Noise, NoiseSampler, seen, front, Shown, UvSoft.xy, from_eye, finish.x);
seen.normal = av_surface_normal(Data, History, DetailNormal, DetailNormalSampler, DetailNormalU, DetailNormalV, seen.warped, Shown.x, seen.normal, av_from_world(from_eye));
seen.away = 1.0 - abs(dot(seen.normal, seen.to_eye));
Indirect = av_surface_occlusion(Data, History, Occlusion, OcclusionSampler, OcclusionU, OcclusionV, seen.warped, Shown.x);
seen.state.x *= finish.w;
Rough = More.z * finish.y;
Metal = More.w * finish.z;
Outward = av_axes_to_world(seen.normal);
float3 colour = seen.pigment * av_paint(Data, History, seen.pattern.x * seen.pattern.y, Shown.x, Shown.y, UvSoft.x, seen.away);
Shine = colour * av_power(seen) * Shows;
)");
	const TCHAR* const Lit = TEXT(R"(
Cover = there - (0.004 + 0.992 * frac(52.9829 * frac(dot(Parameters.SvPosition.xy, float2(0.06711056, 0.00583715)))));
return colour;
)");
	const TCHAR* const Clear = TEXT(R"(
Cover = GetShadowReplaceState() ? av_shades(there, Parameters.SvPosition.xy) : there;
Met = float4(seen.normal, PixelZ * 0.01);
Share = float4(av_through(seen, colour, Rough), Rough);
return colour * (1.0 - av_clear);
)");

	// Layers that move the picture behind them: how far, as a share of the screen.
	const TCHAR* const Bend = TEXT(R"(
FAvLens lens = av_lens(0.0);
float2 slope = float2(ddx(seen.pattern.x), -ddy(seen.pattern.x));
float3 right = ddx(from_eye) * 0.01, up = -ddy(from_eye) * 0.01;
float strength = seen.alpha * av_power(seen);
float steep = length(slope);
float2 way = steep > 0.000001 ? slope / steep : 0.0;
// Metres of the surface that a pixel takes on the way up the pattern: seen from its side the surface has less room to move things.
float pixel = max(length(right * way.x + up * way.y), 0.000001);
// No farther than to the crest of the pattern, or what lies there would show on both sides of it.
float2 push = -way * ResolvedView.ViewSizeAndInvSize.w * min(0.1 * strength * min(1.0, 0.5 * steep / pixel) / pixel, max(0.0, 1.0 - seen.pattern.x) / max(steep, 0.000001));
float reach = 0.05 * abs(ResolvedView.ViewToClip[1][1]) / (lens.ortho ? 1.0 : max(PixelZ * 0.01, 0.05));
if (AV_ON(av_curved)) {
    // The last bit before the outline fades, or the body would show as a cut-out.
    push += float2(dot(lens.right, seen.normal), dot(lens.up, seen.normal)) * seen.away * (1.0 - smoothstep(0.65, 1.0, seen.away)) * strength * reach;
}
push = clamp(push, -0.12, 0.12);
Cover = saturate(seen.alpha * 8.0);
return float2(-push.x * ResolvedView.ViewSizeAndInvSize.y * ResolvedView.ViewSizeAndInvSize.z, push.y);
)");

	const TCHAR* const VolumeVertex = TEXT(R"(
int id = AV_INT(Copy.x) + 1024 * AV_INT(Copy.y);
Carried = float4(eye, (float)id);
return av_to_world(av_box_corner(Data, History, id, Local)) - Local;
)");

	// A number the compiler knows: what only a skin needs costs other volumes nothing.
	const TCHAR* const Volume = TEXT("GasMore.y = 0.0;\n");
	const TCHAR* const March = TEXT(R"(
av_gas(GasKind, Drift, GasMore, KeyWay, KeyColor, Base);
FAvSkin skin;
float4 seen = av_march(Data, History, GasA, GasB, GasASampler, Lattice, LatticeSampler, AV_INT(Carried.w), Carried.xyz, from_eye, SceneZ,
    Parameters.SvPosition.xy, Shows, skin);
Cover = seen.a;
Met = float4(skin.normal, skin.depth);
Share = float4(skin.left, skin.left, skin.left, av_skin);
return seen.rgb;
)");

	const TArray<FName> CommonInputs = { P::Rows, P::Steady, P::Looks, P::Moment, P::State, P::Tint, P::Turned, P::Placed };

	struct FOutput
	{
		const TCHAR* Name;
		ECustomMaterialOutputType Type;
	};

	class FBuilder
	{
	public:
		explicit FBuilder(UMaterial* InMaterial) : Material(InMaterial) {}

		template <typename T> T* Node(int32 X, int32 Y)
		{
			return CastChecked<T>(UMaterialEditingLibrary::CreateMaterialExpression(Material, T::StaticClass(), X, Y));
		}

		/** A piece of the shader files as one node. Its first output is what the code returns. */
		UMaterialExpressionCustom* Code(const TCHAR* Name, const TCHAR* File, const FString& Text, ECustomMaterialOutputType Returns, std::initializer_list<FOutput> More, int32 X)
		{
			UMaterialExpressionCustom* Made = Node<UMaterialExpressionCustom>(X, 0);
			Made->Description = Mark(Name);
			Made->Code = FString(Common) + Text;
			Made->OutputType = Returns;
			Made->Inputs.Reset();
			Made->IncludeFilePaths.Add(File);
			for (const FOutput& Output : More)
			{
				FCustomOutput& Extra = Made->AdditionalOutputs.AddDefaulted_GetRef();
				Extra.OutputName = Output.Name;
				Extra.OutputType = Output.Type;
			}
			FPropertyChangedEvent Changed(UMaterialExpressionCustom::StaticClass()->FindPropertyByName(GET_MEMBER_NAME_CHECKED(UMaterialExpressionCustom, AdditionalOutputs)));
			static_cast<UObject*>(Made)->PostEditChangeProperty(Changed);
			for (const FName& Name4 : CommonInputs) Vector(Made, Name4);
			return Made;
		}

		static FString Mark(const TCHAR* Name) { return FString::Printf(TEXT("AssetStudio %s %d"), Name, P::MaterialVersion); }

		static void Feed(UMaterialExpressionCustom* To, FName Name, UMaterialExpression* From, int32 Output = 0)
		{
			FCustomInput& Input = To->Inputs.AddDefaulted_GetRef();
			Input.InputName = Name;
			Input.Input.Connect(Output, From);
		}

		void Vector(UMaterialExpressionCustom* To, FName Name)
		{
			UMaterialExpressionVectorParameter*& Made = Vectors.FindOrAdd(Name);
			if (!Made)
			{
				Made = Node<UMaterialExpressionVectorParameter>(-1200, 90 * Vectors.Num());
				Made->ParameterName = Name;
			}
			const int32 All = Made->Outputs.IndexOfByPredicate([](const FExpressionOutput& O) { return O.MaskR && O.MaskG && O.MaskB && O.MaskA; });
			if (All != INDEX_NONE) return Feed(To, Name, Made, All);
			UMaterialExpressionAppendVector* Joined = Node<UMaterialExpressionAppendVector>(-1000, 90 * Vectors.Num());
			Joined->A.Connect(0, Made);
			Joined->B.Connect(4, Made);
			Feed(To, Name, Joined);
		}

		void Texture(UMaterialExpressionCustom* To, FName Name, const TCHAR* Default)
		{
			UMaterialExpressionTextureObjectParameter*& Made = Textures.FindOrAdd(Name);
			if (!Made)
			{
				Made = Node<UMaterialExpressionTextureObjectParameter>(-1500, 200 * Textures.Num());
				Made->ParameterName = Name;
				Made->Texture = LoadObject<UTexture>(nullptr, Default);
				Made->AutoSetSampleType();
			}
			Feed(To, Name, Made);
		}
		void Flat(UMaterialExpressionCustom* To, FName Name) { Texture(To, Name, TEXT("/Engine/EngineResources/DefaultTexture.DefaultTexture")); }
		void Solid(UMaterialExpressionCustom* To, FName Name) { Texture(To, Name, TEXT("/Engine/EngineResources/DefaultVolumeTexture.DefaultVolumeTexture")); }

		UMaterialExpression* Channel(int32 Index)
		{
			UMaterialExpressionTextureCoordinate* Made = Node<UMaterialExpressionTextureCoordinate>(-1200, -200 - 100 * Index);
			Made->CoordinateIndex = Index;
			return Made;
		}

		/** Takes an output of the vertex stage to the pixels. */
		UMaterialExpression* Across(UMaterialExpression* From, int32 Output)
		{
			UMaterialExpressionVertexInterpolator* Made = Node<UMaterialExpressionVertexInterpolator>(-300, 100 * Output);
			Made->Input.Connect(Output, From);
			return Made;
		}

		/** What brings light to the same brightness on the screen under every exposure. */
		UMaterialExpression* Shows()
		{
			UMaterialExpressionConstant3Vector* One = Node<UMaterialExpressionConstant3Vector>(-900, -500);
			One->Constant = FLinearColor::White;
			UMaterialExpressionConstant* All = Node<UMaterialExpressionConstant>(-900, -400);
			All->R = 1;
			UMaterialExpressionEyeAdaptationInverse* Made = Node<UMaterialExpressionEyeAdaptationInverse>(-700, -500);
			Made->LightValueInput.Connect(0, One);
			Made->AlphaInput.Connect(0, All);
			return Made;
		}

		UMaterialExpression* Number(float Value)
		{
			UMaterialExpressionConstant* Made = Node<UMaterialExpressionConstant>(-900, -300);
			Made->R = Value;
			return Made;
		}

		UMaterial* Material;

	private:
		TMap<FName, UMaterialExpressionVectorParameter*> Vectors;
		TMap<FName, UMaterialExpressionTextureObjectParameter*> Textures;
	};

	const TCHAR* const SurfaceFile = TEXT("/Plugin/AssetStudioVfx/EffectSurface.ush");
	const TCHAR* const VolumeFile = TEXT("/Plugin/AssetStudioVfx/EffectVolume.ush");

	UMaterialExpressionCustom* Vertices(FBuilder& B)
	{
		UMaterialExpressionCustom* Made = B.Code(TEXT("Vertex"), SurfaceFile, FString(Eye) + SurfaceVertex, CMOT_Float3,
			{ { TEXT("Shown"), CMOT_Float4 }, { TEXT("UvSoft"), CMOT_Float3 }, { TEXT("Facing"), CMOT_Float3 } }, -600);
		for (const FName& Name : { P::Kinds, P::Lines, P::More, P::Axis, P::Held, P::Rope, P::Clear, P::Sheet }) B.Vector(Made, Name);
		for (const FName& Name : { P::Data, P::History, P::Mask }) B.Flat(Made, Name);
		B.Feed(Made, TEXT("Local"), B.Node<UMaterialExpressionPreSkinnedPosition>(-1200, -100));
		B.Feed(Made, TEXT("Up"), B.Node<UMaterialExpressionVertexNormalWS>(-1200, -150));
		B.Feed(Made, TEXT("Uv"), B.Channel(0));
		B.Feed(Made, TEXT("Copy"), B.Channel(1));
		B.Feed(Made, TEXT("Strip"), B.Channel(2));
		B.Material->GetEditorOnlyData()->WorldPositionOffset.Connect(0, Made);
		return Made;
	}

	UMaterialExpressionCustom* Pixels(FBuilder& B, const TCHAR* Name, const TCHAR* Text, ECustomMaterialOutputType Returns, std::initializer_list<FOutput> Outputs, bool bSeesScene)
	{
		UMaterialExpressionCustom* Corners = Vertices(B);
		UMaterialExpressionCustom* Made = B.Code(Name, SurfaceFile, FString(FromEye) + SurfaceSeen + Text, Returns, Outputs, 0);
		for (const FName& Input : { P::Kinds, P::Rope, P::Channel, P::ScaleFlow, P::Sheet, P::Wear, P::Clear }) B.Vector(Made, Input);
		for (const FName& Input : { P::Data, P::History, P::Mask, P::Noise }) B.Flat(Made, Input);
		B.Feed(Made, TEXT("Shown"), B.Across(Corners, 1));
		B.Feed(Made, TEXT("UvSoft"), B.Across(Corners, 2));
		B.Feed(Made, TEXT("Facing"), B.Across(Corners, 3));
		B.Feed(Made, TEXT("SceneZ"), bSeesScene ? B.Node<UMaterialExpressionSceneDepth>(-300, 500) : B.Number(1000000));
		B.Feed(Made, TEXT("PixelZ"), B.Node<UMaterialExpressionPixelDepth>(-300, 600));
		B.Feed(Made, TEXT("Shows"), B.Shows());
		return Made;
	}

	/** The light the pixels give off and the scene behind them. Three outputs of `Made` say how: `Shine` is that light, `Met` the normal and
	 * the metres in front of the camera, `Share` how much of each colour comes through, and the roughness. */
	UMaterialExpressionCustom* Through(FBuilder& B, const TCHAR* File, UMaterialExpressionCustom* Made, int32 Shine, int32 Met, int32 Share)
	{
		const int32 Places = 8;
		UMaterialExpressionCustom* All = B.Code(TEXT("Through"), File, FString(), CMOT_Float3, {}, 900);
		B.Feed(All, TEXT("Shine"), Made, Shine);
		B.Feed(All, TEXT("Share"), Made, Share);
		FString Sum;
		for (int32 i = 0; i < Places; ++i)
		{
			UMaterialExpressionCustom* Way = B.Code(TEXT("Way"), File, FString(FromEye)
				+ FString::Printf(TEXT("return av_behind(Met, from_eye, Share.a, Parameters.SvPosition.xy, %d, %d);\n"), i, Places), CMOT_Float2, {}, 300);
			B.Feed(Way, TEXT("Met"), Made, Met);
			B.Feed(Way, TEXT("Share"), Made, Share);
			UMaterialExpressionSceneColor* Behind = B.Node<UMaterialExpressionSceneColor>(600, 100 * i);
			Behind->InputMode = EMaterialSceneAttributeInputMode::OffsetFraction;
			Behind->Input.Connect(0, Way);
			const FString Place = FString::Printf(TEXT("Place%d"), i);
			B.Feed(All, FName(*Place), Behind);
			Sum += (i ? TEXT(" + ") : TEXT("")) + Place + TEXT(".rgb");
		}
		All->Code += FString::Printf(TEXT("return Shine + Share.rgb * (%s) / %d.0;\n"), *Sum, Places);
		return All;
	}

	void BuildGlow(UMaterial* M)
	{
		FBuilder B(M);
		M->BlendMode = BLEND_AlphaComposite;
		M->SetShadingModel(MSM_Unlit);
		M->TwoSided = true;
		M->bEnableResponsiveAA = true;
		UMaterialExpressionCustom* Made = Pixels(B, TEXT("Glow"), Glow, CMOT_Float3, { { TEXT("Cover"), CMOT_Float1 } }, true);
		M->GetEditorOnlyData()->EmissiveColor.Connect(0, Made);
		M->GetEditorOnlyData()->Opacity.Connect(1, Made);
	}

	void SurfaceMaps(FBuilder& B, UMaterialExpressionCustom* Made)
	{
		B.Vector(Made, P::More);
		B.Flat(Made, P::MetalRough);
		B.Vector(Made, P::MetalRoughU);
		B.Vector(Made, P::MetalRoughV);
		B.Flat(Made, P::DetailNormal);
		B.Vector(Made, P::DetailNormalU);
		B.Vector(Made, P::DetailNormalV);
		B.Flat(Made, P::Occlusion);
		B.Vector(Made, P::OcclusionU);
		B.Vector(Made, P::OcclusionV);
	}

	void BuildLit(UMaterial* M)
	{
		FBuilder B(M);
		M->BlendMode = BLEND_Masked;
		M->SetShadingModel(MSM_DefaultLit);
		M->TwoSided = true;
		M->OpacityMaskClipValue = 0;
		M->bTangentSpaceNormal = false;
		UMaterialExpressionCustom* Made = Pixels(B, TEXT("Lit"), *(FString(Body) + Lit), CMOT_Float3,
			{ { TEXT("Shine"), CMOT_Float3 }, { TEXT("Cover"), CMOT_Float1 }, { TEXT("Outward"), CMOT_Float3 },
			  { TEXT("Rough"), CMOT_Float1 }, { TEXT("Metal"), CMOT_Float1 }, { TEXT("Indirect"), CMOT_Float1 } }, false);
		SurfaceMaps(B, Made);
		UMaterialEditorOnlyData* Data = M->GetEditorOnlyData();
		Data->BaseColor.Connect(0, Made);
		Data->EmissiveColor.Connect(1, Made);
		Data->OpacityMask.Connect(2, Made);
		Data->Normal.Connect(3, Made);
		Data->Roughness.Connect(4, Made);
		Data->Metallic.Connect(5, Made);
		Data->AmbientOcclusion.Connect(6, Made);
	}

	// A body that lets the scene behind it through. Only one side is drawn: a layer has a component for each.
	void BuildClear(UMaterial* M)
	{
		FBuilder B(M);
		M->BlendMode = BLEND_Translucent;
		M->SetShadingModel(MSM_DefaultLit);
		M->TranslucencyLightingMode = TLM_SurfacePerPixelLighting;
		M->TwoSided = false;
		M->bTangentSpaceNormal = false;
		M->bUseTranslucencyVertexFog = false; // the picture it shows has its fog already
		M->bCastDynamicShadowAsMasked = true;
		M->OpacityMaskClipValue = 0.5f;
		UMaterialExpressionCustom* Made = Pixels(B, TEXT("Clear"), *(FString(Body) + Clear), CMOT_Float3,
			{ { TEXT("Shine"), CMOT_Float3 }, { TEXT("Cover"), CMOT_Float1 }, { TEXT("Outward"), CMOT_Float3 }, { TEXT("Met"), CMOT_Float4 }, { TEXT("Share"), CMOT_Float4 },
			  { TEXT("Rough"), CMOT_Float1 }, { TEXT("Metal"), CMOT_Float1 }, { TEXT("Indirect"), CMOT_Float1 } }, false);
		SurfaceMaps(B, Made);
		UMaterialEditorOnlyData* Data = M->GetEditorOnlyData();
		Data->BaseColor.Connect(0, Made);
		Data->EmissiveColor.Connect(0, Through(B, SurfaceFile, Made, 1, 4, 5));
		Data->Opacity.Connect(2, Made);
		Data->Normal.Connect(3, Made);
		Data->Roughness.Connect(6, Made);
		Data->Metallic.Connect(7, Made);
		Data->AmbientOcclusion.Connect(8, Made);
	}

	void BuildBend(UMaterial* M)
	{
		FBuilder B(M);
		M->BlendMode = BLEND_Translucent;
		M->SetShadingModel(MSM_Unlit);
		M->TwoSided = true;
		M->bUseTranslucencyVertexFog = false; // the picture it shows has its fog already
		UMaterialExpressionCustom* Made = Pixels(B, TEXT("Bend"), Bend, CMOT_Float2, { { TEXT("Cover"), CMOT_Float1 } }, true);
		UMaterialExpressionSceneColor* Behind = B.Node<UMaterialExpressionSceneColor>(300, 0);
		Behind->InputMode = EMaterialSceneAttributeInputMode::OffsetFraction;
		Behind->Input.Connect(0, Made);
		M->GetEditorOnlyData()->EmissiveColor.Connect(0, Behind);
		M->GetEditorOnlyData()->Opacity.Connect(1, Made);
	}

	void Gas(UMaterial* M, bool bSkin)
	{
		FBuilder B(M);
		M->BlendMode = BLEND_AlphaComposite;
		M->SetShadingModel(MSM_Unlit);
		M->bDisableDepthTest = true;
		M->bEnableResponsiveAA = true;
		UMaterialExpressionCustom* Corners = B.Code(TEXT("Vertex"), VolumeFile, FString(Eye) + VolumeVertex, CMOT_Float3, { { TEXT("Carried"), CMOT_Float4 } }, -600);
		for (const FName& Name : { P::Data, P::History }) B.Flat(Corners, Name);
		B.Feed(Corners, TEXT("Local"), B.Node<UMaterialExpressionPreSkinnedPosition>(-1200, -100));
		B.Feed(Corners, TEXT("Copy"), B.Channel(1));
		M->GetEditorOnlyData()->WorldPositionOffset.Connect(0, Corners);
		UMaterialExpressionCustom* Made = B.Code(TEXT("Volume"), VolumeFile, FString(FromEye) + (bSkin ? TEXT("") : Volume) + March, CMOT_Float3,
			{ { TEXT("Cover"), CMOT_Float1 }, { TEXT("Met"), CMOT_Float4 }, { TEXT("Share"), CMOT_Float4 } }, 0);
		for (const FName& Name : { P::GasKind, P::Drift, P::GasMore, P::KeyWay, P::KeyColor, P::Base }) B.Vector(Made, Name);
		for (const FName& Name : { P::Data, P::History }) B.Flat(Made, Name);
		for (const FName& Name : { P::GasA, P::GasB, P::Lattice }) B.Solid(Made, Name);
		B.Feed(Made, TEXT("Carried"), B.Across(Corners, 1));
		B.Feed(Made, TEXT("SceneZ"), B.Node<UMaterialExpressionSceneDepth>(-300, 500));
		B.Feed(Made, TEXT("Shows"), B.Shows());
		M->GetEditorOnlyData()->EmissiveColor.Connect(0, bSkin ? Through(B, VolumeFile, Made, 0, 2, 3) : Made);
		M->GetEditorOnlyData()->Opacity.Connect(1, Made);
	}
	void BuildVolume(UMaterial* M) { Gas(M, false); }
	void BuildSkin(UMaterial* M) { Gas(M, true); }

	bool IsCurrent(const UMaterial* M)
	{
		for (const TObjectPtr<UMaterialExpression>& Expression : M->GetExpressions())
			if (const UMaterialExpressionCustom* Code = Cast<UMaterialExpressionCustom>(Expression))
				return Code->Description == FBuilder::Mark(TEXT("Vertex"));
		return false;
	}

	UMaterial* Make(const TCHAR* Name, void (*Fill)(UMaterial*), FString& Problem)
	{
		const FString Path = FString(TEXT("/AssetStudioVfx/Materials/")) + Name;
		UMaterial* M = FPackageName::DoesPackageExist(Path) || FindPackage(nullptr, *Path) ? LoadObject<UMaterial>(nullptr, *(Path + TEXT(".") + Name)) : nullptr;
		if (M && IsCurrent(M)) return M;
		UPackage* Package = M ? M->GetPackage() : CreatePackage(*Path);
		const bool bNew = !M;
		if (bNew) M = NewObject<UMaterial>(Package, Name, RF_Public | RF_Standalone);
		else UMaterialEditingLibrary::DeleteAllMaterialExpressions(M);
		Fill(M);
		M->PreEditChange(nullptr);
		M->PostEditChange();
		if (bNew) FAssetRegistryModule::AssetCreated(M);
		Package->MarkPackageDirty();
		FSavePackageArgs Args;
		Args.TopLevelFlags = RF_Public | RF_Standalone;
		const FString File = FPackageName::LongPackageNameToFilename(Path, FPackageName::GetAssetPackageExtension());
		if (!UPackage::SavePackage(Package, M, *File, Args)) Problem = FString::Printf(TEXT("cannot save %s"), *File);
		return M;
	}
}

FStudioEffectMaterials FStudioEffectMaterials::Get()
{
	FStudioEffectMaterials Out;
	Out.Glow = Make(TEXT("M_StudioEffectGlow"), BuildGlow, Out.Problem);
	Out.Lit = Make(TEXT("M_StudioEffectLit"), BuildLit, Out.Problem);
	Out.Clear = Make(TEXT("M_StudioEffectClear"), BuildClear, Out.Problem);
	Out.Bend = Make(TEXT("M_StudioEffectBend"), BuildBend, Out.Problem);
	Out.Volume = Make(TEXT("M_StudioEffectVolume"), BuildVolume, Out.Problem);
	Out.Skin = Make(TEXT("M_StudioEffectSkin"), BuildSkin, Out.Problem);
	return Out;
}
