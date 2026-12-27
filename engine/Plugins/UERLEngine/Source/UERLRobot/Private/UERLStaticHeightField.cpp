#include "UERLStaticHeightField.h"
#include "UERLHeightFieldSampling.h"

#include "Components/SceneComponent.h"

AUERLHeightFieldBaker::AUERLHeightFieldBaker()
{
	PrimaryActorTick.bCanEverTick = false;
	USceneComponent* Origin = CreateDefaultSubobject<USceneComponent>(TEXT("GridOrigin"));
	Origin->SetMobility(EComponentMobility::Static);
	SetRootComponent(Origin);
}

bool FUERLBakedHeightGrid::TryGetWorldHeightCm(FVector2D XY, double& OutZCm) const
{
	return UERLHeightFieldPrivate::HasValidLayout(*this)
		&& UERLHeightFieldPrivate::TrySampleValidGrid(*this, XY, OutZCm);
}

void AUERLHeightFieldBaker::BakeHeightField()
{
#if WITH_EDITOR
	FString Error;
	if (!Bake(Error)) { UE_LOG(LogTemp, Error, TEXT("Height field bake failed: %s"), *Error); }
#endif
}
