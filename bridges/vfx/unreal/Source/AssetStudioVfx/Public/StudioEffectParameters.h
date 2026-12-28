#pragma once

#include "CoreMinimal.h"

// What the player hands to the materials, four numbers at a time. The importer builds the materials with inputs of the same
// names, and the files in Shaders/ say what each number means.
namespace StudioEffectParameters
{
	// Bumped whenever the materials have to be built anew.
	constexpr int32 MaterialVersion = 8;

	inline const FName Rows = TEXT("Rows"), Steady = TEXT("Steady"), Looks = TEXT("Looks"), Moment = TEXT("Moment"), State = TEXT("State"),
		Tint = TEXT("Tint"), Turned = TEXT("Turned"), Placed = TEXT("Placed");
	inline const FName Kinds = TEXT("Kinds"), Lines = TEXT("Lines"), More = TEXT("More"), Axis = TEXT("Axis"), Held = TEXT("Held"), Rope = TEXT("Rope"), Channel = TEXT("Channel"),
		ScaleFlow = TEXT("ScaleFlow"), Sheet = TEXT("Sheet"), Wear = TEXT("Wear"), Clear = TEXT("Clear");
	inline const FName GasKind = TEXT("GasKind"), Drift = TEXT("Drift"), GasMore = TEXT("GasMore"), KeyWay = TEXT("KeyWay"), KeyColor = TEXT("KeyColor"),
		Base = TEXT("Base");
	inline const FName MetalRough = TEXT("MetalRough"), MetalRoughU = TEXT("MetalRoughU"), MetalRoughV = TEXT("MetalRoughV");
	inline const FName DetailNormal = TEXT("DetailNormal"), DetailNormalU = TEXT("DetailNormalU"), DetailNormalV = TEXT("DetailNormalV");
	inline const FName Occlusion = TEXT("Occlusion"), OcclusionU = TEXT("OcclusionU"), OcclusionV = TEXT("OcclusionV");
	inline const FName Data = TEXT("Data"), History = TEXT("History"), Mask = TEXT("Mask"), Noise = TEXT("Noise"), GasA = TEXT("GasA"), GasB = TEXT("GasB"),
		Lattice = TEXT("Lattice");
}
