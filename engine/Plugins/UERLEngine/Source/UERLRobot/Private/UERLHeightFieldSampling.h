#pragma once

#include "UERLHeightFieldMath.h"
#include "UERLStaticHeightField.h"

namespace UERLHeightFieldPrivate
{
	inline bool HasValidLayout(const FUERLBakedHeightGrid& Grid)
	{
		const int64 Count = int64(Grid.Cells.X) * Grid.Cells.Y;
		return Grid.Cells.X > 0 && Grid.Cells.Y > 0 && Count == Grid.HeightsCm.Num()
			&& (Count + 7) / 8 == Grid.ValidBits.Num() && Grid.CellSizeCm > 0.0
			&& FMath::IsFinite(Grid.CellSizeCm) && !Grid.OriginCm.ContainsNaN();
	}

	inline bool TrySampleValidGrid(const FUERLBakedHeightGrid& Grid, FVector2D XY, double& OutZCm)
	{
		const double GX = (XY.X - Grid.OriginCm.X) / Grid.CellSizeCm;
		const double GY = (XY.Y - Grid.OriginCm.Y) / Grid.CellSizeCm;
		const int32 Index = UERLHeightFieldMath::CellIndex(GX, GY, Grid.Cells.X, Grid.Cells.Y);
		if (Index == INDEX_NONE || (Grid.ValidBits[Index / 8] & (1u << (Index % 8))) == 0
			|| !FMath::IsFinite(Grid.HeightsCm[Index]))
		{
			return false;
		}
		OutZCm = Grid.OriginCm.Z + Grid.HeightsCm[Index];
		return true;
	}
}
