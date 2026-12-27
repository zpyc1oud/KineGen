#pragma once

#include "CoreMinimal.h"

struct FUERLFixedPhysicsTick;

struct FUERLFixedControl
{
	TFunction<int32()> StepsUntilControl;
	TFunction<void(float)> AfterPhysics;
};

UERLROBOT_API void RegisterUERLFixedControl(
	const TSharedPtr<FUERLFixedPhysicsTick>& Tick,
	const TSharedRef<FUERLFixedControl>& Control);
