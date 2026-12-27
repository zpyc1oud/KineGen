#pragma once

#include "CoreMinimal.h"
#include "Chaos/ChaosEngineInterface.h"
#include "Chaos/ParticleHandle.h"
#include "Chaos/UERLChaosSlotRegistry.h"
#include "UERLActuatorLaw.h"
#include "UERLGenericRobotKinematics.h"

namespace Chaos
{
	class FJointConstraintPhysicsProxy;
	class FPBDJointConstraintHandle;
	class FPBDJointSettings;
}

namespace UERLChaosMath
{
	constexpr float GroundSupportForceThresholdN = 1.0e-3f;
	constexpr double GroundSupportNormalCosThreshold = 0.5;

	struct FSimDriveAxis
	{
		EUERLJointCoordinate Coordinate = EUERLJointCoordinate::None;
		int32 FlatJointIndex = INDEX_NONE;
		int32 FlatTargetIndex = INDEX_NONE;
		double Stiffness = 0.0;
		double Damping = 0.0;
		double EffortLimit = 0.0;
	};

	struct FSimDriveActuator
	{
		FQuat ChildRefRotation = FQuat::Identity;
		FQuat ParentRefRotation = FQuat::Identity;
		Chaos::FJointConstraintPhysicsProxy* JointProxy = nullptr;
		FPhysicsActorHandle Child = nullptr;
		FPhysicsActorHandle Parent = nullptr;
		int32 SlotIdx = 0;
		int32 AxisCount = 0;
		FSimDriveAxis Axes[3];
		bool bHasTwist = false;
		bool bHasSwing = false;

		bool SupportsSwingDrive(const FConstraintInstance& Constraint) const;
	};

	struct FSimEffortActuator
	{
		int32 SlotIdx = 0;
		int32 FlatJointIndex = INDEX_NONE;
		FPhysicsActorHandle Child = nullptr;
		FPhysicsActorHandle Parent = nullptr;
		bool bParentSimulated = false;
		bool bPrismatic = false;
		FTransform ChildRefFrame = FTransform::Identity;
		FTransform ParentRefFrame = FTransform::Identity;
		EUERLJointCoordinate Coordinate = EUERLJointCoordinate::None;
		UERLRobot::FUERLActuatorLawConfig Law;
		int32 FlatTargetIndex = INDEX_NONE;
	};

	UERLRobot::FUERLActuatorLawConfig MakeActuatorLawConfig(const FUERLActuatorConfig& Actuator);
	bool IsDynamicBody(const Chaos::FRigidBodyHandle_Internal& Body);
	bool IsContactStateAccepted(EUERLCollisionIsolationMode Mode, Chaos::EObjectStateType OtherState);

	void ConfigureDriveSettings(Chaos::FPBDJointSettings& Settings, const FSimDriveActuator& Drive, float TorqueScale);
	void ApplyDriveParamsPT(
		Chaos::FPBDJointConstraintHandle& HandlePT,
		const FSimDriveActuator& Drive,
		float TorqueScale);

	float ComputeDriveAppliedTorquePT(
		const FSimDriveActuator& Drive,
		const FSimDriveAxis& Axis,
		float Target,
		float TorqueScale);

	float ApplyEffortActuatorPT(
		const FSimEffortActuator& Actuator,
		float Target,
		float TorqueScale);

	FVector ResolveSlotGroundUp(const FUERLChaosSlotCache& Slot);
	bool SlotRequiresGroundWhitelist(const FUERLChaosSlotCache& Slot);

	void AccumulateBodyCollisionsPT(
		Chaos::FPBDRigidParticleHandle* Particle,
		const TArray<Chaos::FGeometryParticleHandle*, TInlineAllocator<32>>& SlotParticles,
		TConstArrayView<Chaos::FUniqueIdx> SlotGroundIds,
		EUERLCollisionIsolationMode Mode,
		const FVector& GroundUp,
		bool bRequireGroundWhitelist,
		double InvCmDt,
		FVector& OutNetImpulse,
		bool& bOutGroundSupported);
}
