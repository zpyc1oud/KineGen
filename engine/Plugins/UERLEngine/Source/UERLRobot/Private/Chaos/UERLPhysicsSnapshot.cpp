#include "UERLPhysicsSnapshot.h"

#include "Async/TaskGraphInterfaces.h"
#include "CollisionQueryParams.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "GameFramework/WorldSettings.h"
#include "Misc/ConfigCacheIni.h"
#include "PBDRigidsSolver.h"
#include "Physics/Experimental/PhysScene_Chaos.h"
#include "PhysicsEngine/BodyInstance.h"
#include "PhysicsEngine/PhysicsSettings.h"
#include "UERLFixedControl.h"

namespace
{
	TMap<TWeakObjectPtr<UWorld>, TWeakPtr<FUERLFixedPhysicsTick>> FixedPhysicsTicks;

	bool SupportsFixedStep(const UPhysicsSettings& Settings, float PhysicsDt)
	{
		return Settings.bSubstepping && !Settings.bTickPhysicsAsync
			&& !Settings.PhysicsPrediction.bEnablePhysicsPrediction
			&& Settings.MaxSubsteps > 0 && Settings.MinPhysicsDeltaTime < PhysicsDt
			&& Settings.MaxSubstepDeltaTime == PhysicsDt;
	}

	bool PhysicsSnapshotFail(FString& OutError, const TCHAR* Message)
	{
		OutError = Message;
		return false;
	}
}

struct FUERLFixedPhysicsTick final : FTickFunction, TSharedFromThis<FUERLFixedPhysicsTick>
{
	FUERLFixedPhysicsTick(UWorld& InWorld, float InPhysicsDt)
		: World(&InWorld), PhysicsDt(InPhysicsDt)
	{
		TickGroup = TG_StartPhysics;
		EndTickGroup = TG_StartPhysics;
		bCanEverTick = true;
		if (SupportsFixedStep(*UPhysicsSettings::Get(), PhysicsDt))
		{
			RegisterTickFunction(InWorld.PersistentLevel);
			// World setup normally sets this flag, but may not have run yet.
			InWorld.StartPhysicsTickFunction.bCanEverTick = true;
			InWorld.StartPhysicsTickFunction.AddPrerequisite(&InWorld, *this);
		}
	}

	static void Release(FUERLFixedPhysicsTick* Tick)
	{
		FixedPhysicsTicks.Remove(Tick->World);
		if (UWorld* CurrentWorld = Tick->World.Get())
		{
			CurrentWorld->StartPhysicsTickFunction.RemovePrerequisite(CurrentWorld, *Tick);
		}
		if (!Tick->IsCompletionHandleValid())
		{
			delete Tick;
			return;
		}

		// Unregistering cannot revoke the raw pointer already queued by TickTaskManager.
		const FGraphEventRef Completion = Tick->GetCompletionHandle();
		Tick->UnRegisterTickFunction();
		Tick->SetTickFunctionEnable(false);
		FFunctionGraphTask::CreateAndDispatchWhenReady(
			[Tick] { delete Tick; }, TStatId(), Completion, ENamedThreads::GameThread);
	}

	FString DiagnosticMessage() override { return TEXT("KineGen fixed physics step"); }

	void ExecuteTick(float DeltaTime, ELevelTick, ENamedThreads::Type, const FGraphEventRef& Completion) override
	{
		UWorld* CurrentWorld = World.Get();
		FPhysScene* Scene = CurrentWorld ? CurrentWorld->GetPhysicsScene() : nullptr;
		const UPhysicsSettings* Settings = UPhysicsSettings::Get();
		if (!Scene || !CurrentWorld->StartPhysicsTickFunction.IsTickFunctionRegistered()
			|| !CurrentWorld->StartPhysicsTickFunction.IsTickFunctionEnabled()
			|| !SupportsFixedStep(*Settings, PhysicsDt) || Scene->GetNetworkDeltaTimeScale() != 1.0f)
		{
			Remainder = 0.0;
			return;
		}

		// UWorld has supplied the render delta. Give Chaos only whole training steps,
		// retaining the fractional part even when a hitch exhausts the substep budget.
		const double Carry = Remainder;
		Remainder += DeltaTime;
		// Fixed-rate frame deltas can land a few nanoseconds either side of a step
		// boundary. Don't carry this rounding error into the next group of frames.
		constexpr double StepTolerance = 1.e-6;
		const double WholeSteps = FMath::FloorToDouble(Remainder / PhysicsDt + StepTolerance);
		Remainder -= WholeSteps * PhysicsDt;
		if (FMath::Abs(Remainder) <= StepTolerance * PhysicsDt)
		{
			Remainder = 0.0;
		}
		const int32 Count = static_cast<int32>(FMath::Min(WholeSteps, static_cast<double>(Settings->MaxSubsteps)));
		if (Count == 0)
		{
			// A zero-dt Chaos dispatch drains input without running actuator callbacks.
			// Leave pending input intact for the next completed step.
			if (CurrentWorld->StartPhysicsTickFunction.IsTickFunctionEnabled()
				&& CurrentWorld->EndPhysicsTickFunction.IsTickFunctionEnabled())
			{
				CurrentWorld->StartPhysicsTickFunction.SetTickFunctionEnable(false);
				CurrentWorld->EndPhysicsTickFunction.SetTickFunctionEnable(false);
				const auto Restore = MakeShared<FDelegateHandle>();
				*Restore = FWorldDelegates::OnWorldPostActorTick.AddLambda(
					[ExpectedWorld = World, Restore](UWorld* Ticked, ELevelTick, float)
					{
						if (ExpectedWorld.IsValid() && Ticked != ExpectedWorld.Get())
						{
							return;
						}
						if (UWorld* Skipped = ExpectedWorld.Get())
						{
							Skipped->StartPhysicsTickFunction.SetTickFunctionEnable(true);
							Skipped->EndPhysicsTickFunction.SetTickFunctionEnable(true);
						}
						FWorldDelegates::OnWorldPostActorTick.Remove(*Restore);
					});
			}
			return;
		}
		Controls.RemoveAll([](const auto& Weak) { return !Weak.IsValid(); });
		Schedule(*CurrentWorld, *Scene, Count, Carry, Completion);
	}

	void Schedule(UWorld& CurrentWorld, FPhysScene& Scene, int32 Remaining, double Carry, const FGraphEventRef& Completion)
	{
		int32 Count = Remaining;
		for (const auto& Weak : Controls)
		{
			if (const auto Control = Weak.Pin())
			{
				const int32 UntilControl = Control->StepsUntilControl();
				if (UntilControl > 0)
				{
					Count = FMath::Min(Count, UntilControl);
				}
			}
		}

		const UPhysicsSettings* Settings = UPhysicsSettings::Get();
		const FVector Gravity(0.0, 0.0, CurrentWorld.GetGravityZ());
		Scene.SetUpForFrame(&Gravity, Count * PhysicsDt, Settings->MinPhysicsDeltaTime,
			Settings->MaxPhysicsDeltaTime, PhysicsDt, Count, true);
		if (Count == Remaining)
		{
			// The normal world physics ticks and post-physics control handle the suffix.
			return;
		}

		// Wait through the task graph so Chaos can still schedule work on the game thread.
		auto Continue = [Self = AsShared(), Snapshot = Controls, Left = Remaining - Count,
			GameDelta = static_cast<float>(Count * PhysicsDt - Carry)](ENamedThreads::Type, const FGraphEventRef& Done)
		{
			UWorld* ActiveWorld = Self->World.Get();
			FPhysScene* ActiveScene = ActiveWorld ? ActiveWorld->GetPhysicsScene() : nullptr;
			if (!ActiveScene)
			{
				return;
			}
			ActiveScene->EndFrame();
			for (const auto& Weak : Snapshot)
			{
				if (const auto Control = Weak.Pin(); Control && Control->StepsUntilControl() != MAX_int32)
				{
					Control->AfterPhysics(GameDelta);
				}
			}
			Self->Schedule(*ActiveWorld, *ActiveScene, Left, 0.0, Done);
		};
		Scene.StartFrame();
		const FGraphEventArray Events = Scene.GetCompletionEvents();
		Completion->DontCompleteUntil(FFunctionGraphTask::CreateAndDispatchWhenReady(
			MoveTemp(Continue), TStatId(), &Events, ENamedThreads::GameThread));
	}

	TArray<TWeakPtr<FUERLFixedControl>> Controls;
	TWeakObjectPtr<UWorld> World;
	float PhysicsDt;
	double Remainder = 0.0;
};

void RegisterUERLFixedControl(
	const TSharedPtr<FUERLFixedPhysicsTick>& Tick,
	const TSharedRef<FUERLFixedControl>& Control)
{
	check(IsInGameThread());
	if (Tick && Tick->IsTickFunctionRegistered())
	{
		Tick->Controls.AddUnique(Control);
	}
}

bool AcquireUERLFixedPhysicsTick(
	UWorld& World,
	double PhysicsDt,
	TSharedPtr<FUERLFixedPhysicsTick>& OutTick,
	FString& OutError)
{
	check(IsInGameThread());
	const float Step = static_cast<float>(PhysicsDt);
	OutTick = FixedPhysicsTicks.FindRef(&World).Pin();
	if (OutTick)
	{
		if (OutTick->PhysicsDt != Step)
		{
			OutError = FString::Printf(TEXT("World already uses physics_dt=%.9g, requested %.9g"),
				OutTick->PhysicsDt, PhysicsDt);
			OutTick.Reset();
			return false;
		}
		return true;
	}

	bool bUseFixedPhysicsStep = false;
	GConfig->GetBool(TEXT("KineGen"), TEXT("bUseFixedPhysicsStep"), bUseFixedPhysicsStep, GEngineIni);
	if (bUseFixedPhysicsStep && World.PersistentLevel && UPhysicsSettings::Get()->bSubstepping)
	{
		OutTick = MakeShareable(new FUERLFixedPhysicsTick(World, Step), &FUERLFixedPhysicsTick::Release);
		FixedPhysicsTicks.Add(&World, OutTick);
	}
	return true;
}

bool ReadUERLPhysicsSnapshot(
	const UWorld& World,
	const AActor* Owner,
	FUERLPhysicsSnapshot& OutSnapshot,
	FString& OutError)
{
	OutSnapshot = FUERLPhysicsSnapshot();
	OutError.Reset();

	const UPhysicsSettings* Settings = UPhysicsSettings::Get();
	if (!Settings)
	{
		return PhysicsSnapshotFail(OutError, TEXT("UPhysicsSettings is unavailable"));
	}
	const AWorldSettings* WorldSettings = World.GetWorldSettings();
	if (!WorldSettings)
	{
		return PhysicsSnapshotFail(OutError, TEXT("WorldSettings is unavailable"));
	}

	OutSnapshot.bTickPhysicsAsync = Settings->bTickPhysicsAsync;
	OutSnapshot.AsyncFixedTimeStepSize = static_cast<double>(Settings->AsyncFixedTimeStepSize);
	OutSnapshot.bSubsteppingAsync = Settings->bSubsteppingAsync;
	OutSnapshot.bSubstepping = Settings->bSubstepping;
	OutSnapshot.MaxSubstepDeltaTime = static_cast<double>(Settings->MaxSubstepDeltaTime);
	OutSnapshot.MaxSubsteps = Settings->MaxSubsteps;
	OutSnapshot.MinPhysicsDeltaTime = static_cast<double>(Settings->MinPhysicsDeltaTime);
	OutSnapshot.MaxPhysicsDeltaTime = static_cast<double>(Settings->MaxPhysicsDeltaTime);
	OutSnapshot.WorldTimeDilation = static_cast<double>(WorldSettings->GetEffectiveTimeDilation());
	OutSnapshot.GravityZ = static_cast<double>(WorldSettings->GetGravityZ());
	if (Owner)
	{
		OutSnapshot.OwnerTimeDilation = static_cast<double>(Owner->CustomTimeDilation);
		OutSnapshot.bOwnerTimeDilationKnown = true;
	}

	if (World.GetPhysicsScene())
	{
		if (Chaos::FPhysicsSolver* Solver = World.GetPhysicsScene()->GetSolver())
		{
			OutSnapshot.SolverPath = FName(TEXT("Chaos"));
			OutSnapshot.bHasSolver = true;
		}
	}
	return true;
}

bool ReadUERLSolverClock(
	const UWorld& World,
	FUERLSolverClockSnapshot& OutClock,
	FString& OutError)
{
	OutClock = FUERLSolverClockSnapshot();
	OutError.Reset();
	if (!World.GetPhysicsScene())
	{
		return PhysicsSnapshotFail(OutError, TEXT("World physics scene is unavailable"));
	}
	Chaos::FPhysicsSolver* Solver = World.GetPhysicsScene()->GetSolver();
	if (!Solver)
	{
		return PhysicsSnapshotFail(OutError, TEXT("World Chaos solver is unavailable"));
	}

	OutClock.Frame = Solver->GetCurrentFrame();
	OutClock.SolverTime = static_cast<double>(Solver->GetSolverTime());
	OutClock.LastDt = static_cast<double>(Solver->GetLastDt());
	if (!FMath::IsFinite(OutClock.SolverTime) || !FMath::IsFinite(OutClock.LastDt))
	{
		OutClock = FUERLSolverClockSnapshot();
		return PhysicsSnapshotFail(OutError, TEXT("World Chaos solver clock is not finite"));
	}
	return true;
}

bool MeasureUERLWorldStaticClearanceMeters(
	UWorld& World,
	const FVector& Location,
	const FVector& Up,
	double& OutMeters,
	FString& OutError,
	const AActor* IgnoreActor,
	ECollisionChannel GroundTraceChannel)
{
	OutMeters = 0.0;
	OutError.Reset();
	if (Location.ContainsNaN() || Up.ContainsNaN() || !Up.IsNormalized())
	{
		return PhysicsSnapshotFail(OutError, TEXT("clearance probe location is invalid"));
	}
	FCollisionQueryParams QueryParams(FCollisionQueryParams::DefaultQueryParam);
	QueryParams.bTraceComplex = false;
	if (IgnoreActor)
	{
		QueryParams.AddIgnoredActor(IgnoreActor);
	}
	FHitResult Hit;
	const FVector TraceStart = Location + Up * 10.0;
	const FVector TraceEnd = Location - Up * 10000.0;
	if (!World.LineTraceSingleByChannel(
			Hit,
			TraceStart,
			TraceEnd,
			GroundTraceChannel,
			QueryParams)
		|| !Hit.bBlockingHit)
	{
		return PhysicsSnapshotFail(OutError, TEXT("no ground under the robot to measure start clearance"));
	}
	OutMeters = FVector::DotProduct(Location - Hit.ImpactPoint, Up) / 100.0;
	if (!FMath::IsFinite(OutMeters) || OutMeters <= 0.0)
	{
		OutMeters = 0.0;
		return PhysicsSnapshotFail(OutError, TEXT("measured start clearance is not a positive finite height"));
	}
	return true;
}

bool ReadUERLSimulatedBodyMass(
	const USkeletalMeshComponent& Component,
	FName BoneName,
	FUERLSimulatedBodyMassSnapshot& OutSnapshot)
{
	OutSnapshot = FUERLSimulatedBodyMassSnapshot();
	const FBodyInstance* Instance = Component.GetBodyInstance(BoneName);
	if (!Instance)
	{
		return false;
	}
	OutSnapshot.MassKg = Instance->GetBodyMass();
	OutSnapshot.InertiaTensor = Instance->GetBodyInertiaTensor();
	OutSnapshot.MassSpaceLocalRotation = Instance->GetMassSpaceLocal().GetRotation();
	OutSnapshot.LocalCenterOfMass = Instance->GetUnrealWorldTransform().InverseTransformPosition(Instance->GetCOMPosition());
	OutSnapshot.bInertiaConditioningEnabled = Instance->IsInertiaConditioningEnabled();
	return true;
}
