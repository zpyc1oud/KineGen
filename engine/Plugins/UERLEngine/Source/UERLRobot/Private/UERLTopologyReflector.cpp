#include "UERLTopologyReflector.h"
#include "UERLGenericRobotKinematics.h"
#include "UERLRobotLog.h"
#include "UERLTopologyReflectionInternal.h"

#include "AnimationRuntime.h"
#include "Engine/SkeletalMesh.h"
#include "PhysicsEngine/ConstraintInstance.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/PhysicsConstraintTemplate.h"
#include "PhysicsEngine/SkeletalBodySetup.h"

namespace UERLTopologyReflectorDetail
{
	struct FReflectedCoordinate
	{
		EUERLJointCoordinate Coordinate = EUERLJointCoordinate::None;
		EUERLJointCoordinateType CoordinateType = EUERLJointCoordinateType::None;
		bool bHasPositionLimit = false;
		double LowerLimit = 0.0;
		double UpperLimit = 0.0;
	};

	void AppendLinearCoordinate(
		ELinearConstraintMotion Motion,
		float LimitCentimetres,
		EUERLJointCoordinate Coordinate,
		TArray<FReflectedCoordinate>& OutLinear)
	{
		if (Motion == ELinearConstraintMotion::LCM_Locked)
		{
			return;
		}
		FReflectedCoordinate Entry;
		Entry.Coordinate = Coordinate;
		Entry.CoordinateType = EUERLJointCoordinateType::Prismatic;
		if (Motion == ELinearConstraintMotion::LCM_Limited)
		{
			const double LimitMetres = static_cast<double>(LimitCentimetres) / 100.0;
			Entry.bHasPositionLimit = true;
			Entry.LowerLimit = -LimitMetres;
			Entry.UpperLimit = LimitMetres;
		}
		OutLinear.Add(Entry);
	}

	void AppendAngularCoordinate(
		EAngularConstraintMotion Motion,
		float LimitDegrees,
		EUERLJointCoordinate Coordinate,
		TArray<FReflectedCoordinate>& OutAngular)
	{
		if (Motion == EAngularConstraintMotion::ACM_Locked)
		{
			return;
		}
		FReflectedCoordinate Entry;
		Entry.Coordinate = Coordinate;
		Entry.CoordinateType = EUERLJointCoordinateType::Revolute;
		if (Motion == EAngularConstraintMotion::ACM_Limited)
		{
			const double LimitRadians = FMath::DegreesToRadians(static_cast<double>(LimitDegrees));
			Entry.bHasPositionLimit = true;
			Entry.LowerLimit = -LimitRadians;
			Entry.UpperLimit = LimitRadians;
		}
		OutAngular.Add(Entry);
	}

	void ReflectConstraintCoordinates(
		const FConstraintInstance& Instance,
		TArray<FReflectedCoordinate>& OutLinear,
		TArray<FReflectedCoordinate>& OutAngular)
	{
		AppendLinearCoordinate(
			Instance.GetLinearXMotion(), Instance.GetLinearLimit(), EUERLJointCoordinate::LinearX, OutLinear);
		AppendLinearCoordinate(
			Instance.GetLinearYMotion(), Instance.GetLinearLimit(), EUERLJointCoordinate::LinearY, OutLinear);
		AppendLinearCoordinate(
			Instance.GetLinearZMotion(), Instance.GetLinearLimit(), EUERLJointCoordinate::LinearZ, OutLinear);
		AppendAngularCoordinate(
			Instance.GetAngularSwing1Motion(), Instance.GetAngularSwing1Limit(), EUERLJointCoordinate::Swing1, OutAngular);
		AppendAngularCoordinate(
			Instance.GetAngularSwing2Motion(), Instance.GetAngularSwing2Limit(), EUERLJointCoordinate::Swing2, OutAngular);
		AppendAngularCoordinate(
			Instance.GetAngularTwistMotion(), Instance.GetAngularTwistLimit(), EUERLJointCoordinate::Twist, OutAngular);
	}

	bool IsFinitePositionLimit(const FUERLJointTopology& Joint)
	{
		return !Joint.bHasPositionLimit
			|| (FMath::IsFinite(Joint.LowerLimit) && FMath::IsFinite(Joint.UpperLimit)
				&& Joint.LowerLimit <= Joint.UpperLimit);
	}

	void CanonicalizeTopology(FUERLRobotTopology& Topology)
	{
		const TArray<FName> OldBodyNames = Topology.BodyNames;
		const TArray<EUERLBodyMotionType> OldMotionTypes = Topology.BodyMotionTypes;
		const TArray<FUERLJointTopology> OldJoints = Topology.Joints;
		TArray<int32> BodyOrder;
		TArray<int32> JointOrder;
		TFunction<void(int32)> Visit = [&](int32 BodyIndex)
		{
			BodyOrder.Add(BodyIndex);
			TArray<int32> Children;
			for (int32 JointIndex = 0; JointIndex < OldJoints.Num(); ++JointIndex)
			{
				if (OldJoints[JointIndex].ParentBodyIndex == BodyIndex)
				{
					Children.Add(JointIndex);
				}
			}
			Children.Sort([&](int32 Left, int32 Right)
			{
				const FString LeftName = OldBodyNames[OldJoints[Left].ChildBodyIndex].ToString();
				const FString RightName = OldBodyNames[OldJoints[Right].ChildBodyIndex].ToString();
				if (LeftName != RightName)
				{
					return LeftName < RightName;
				}
				return static_cast<uint8>(OldJoints[Left].Coordinate) < static_cast<uint8>(OldJoints[Right].Coordinate);
			});
			int32 Index = 0;
			while (Index < Children.Num())
			{
				const int32 ChildBody = OldJoints[Children[Index]].ChildBodyIndex;
				while (Index < Children.Num() && OldJoints[Children[Index]].ChildBodyIndex == ChildBody)
				{
					JointOrder.Add(Children[Index]);
					++Index;
				}
				Visit(ChildBody);
			}
		};
		Visit(Topology.RootBodyIndex);

		TArray<int32> NewBodyIndex;
		NewBodyIndex.Init(INDEX_NONE, OldBodyNames.Num());
		Topology.BodyNames.Reset(BodyOrder.Num());
		Topology.BodyMotionTypes.Reset(BodyOrder.Num());
		for (int32 OldBodyIndex : BodyOrder)
		{
			NewBodyIndex[OldBodyIndex] = Topology.BodyNames.Num();
			Topology.BodyNames.Add(OldBodyNames[OldBodyIndex]);
			Topology.BodyMotionTypes.Add(OldMotionTypes[OldBodyIndex]);
		}
		Topology.Joints.Reset(JointOrder.Num());
		for (int32 OldJointIndex : JointOrder)
		{
			FUERLJointTopology Joint = OldJoints[OldJointIndex];
			Joint.ParentBodyIndex = NewBodyIndex[Joint.ParentBodyIndex];
			Joint.ChildBodyIndex = NewBodyIndex[Joint.ChildBodyIndex];
			Topology.Joints.Add(MoveTemp(Joint));
		}
		Topology.RootBodyIndex = 0;
	}

	bool ReflectDefaultPositions(
		const USkeletalMesh& Mesh,
		FUERLRobotTopology& Topology,
		FString& OutError)
	{
		const FReferenceSkeleton& RefSkeleton = Mesh.GetRefSkeleton();
		for (FUERLJointTopology& Joint : Topology.Joints)
		{
			const int32 ChildBoneIndex = RefSkeleton.FindBoneIndex(Topology.BodyNames[Joint.ChildBodyIndex]);
			const int32 ParentBoneIndex = RefSkeleton.FindBoneIndex(Topology.BodyNames[Joint.ParentBodyIndex]);
			if (ChildBoneIndex == INDEX_NONE || ParentBoneIndex == INDEX_NONE)
			{
				OutError = FString::Printf(
					TEXT("robot SkeletalMesh reference pose is missing joint '%s' bodies"), *Joint.Name.ToString());
				return false;
			}
			const FTransform ChildBody = FAnimationRuntime::GetComponentSpaceTransformRefPose(
				RefSkeleton, ChildBoneIndex);
			const FTransform ParentBody = FAnimationRuntime::GetComponentSpaceTransformRefPose(
				RefSkeleton, ParentBoneIndex);
			const FTransform ChildFrame(
				Joint.ChildFrame.Rotation, Joint.ChildFrame.PositionMetres * 100.0, FVector::OneVector);
			const FTransform ParentFrame(
				Joint.ParentFrame.Rotation, Joint.ParentFrame.PositionMetres * 100.0, FVector::OneVector);
			Joint.DefaultPosition = MeasureGenericJointPosition(
				ComposeGenericConstraintFrameWorld(ChildFrame, ChildBody),
				ComposeGenericConstraintFrameWorld(ParentFrame, ParentBody),
				Joint.Coordinate);
			if (!FMath::IsFinite(Joint.DefaultPosition))
			{
				OutError = FString::Printf(
					TEXT("robot joint '%s' has a non-finite canonical position"), *Joint.Name.ToString());
				return false;
			}
		}
		return true;
	}

	bool ReflectBodySetups(
		const TArray<TObjectPtr<USkeletalBodySetup>>& BodySetups,
		FUERLRobotTopology& OutTopology,
		TMap<FName, int32>& OutBodyIndexByBone,
		FString& OutError)
	{
		if (BodySetups.Num() == 0)
		{
			OutError = TEXT("robot PhysicsAsset declares no bodies");
			return false;
		}

		OutTopology.BodyNames.Reserve(BodySetups.Num());
		OutTopology.BodyMotionTypes.Reserve(BodySetups.Num());
		for (const TObjectPtr<USkeletalBodySetup>& BodySetup : BodySetups)
		{
			if (!BodySetup || BodySetup->BoneName.IsNone())
			{
				OutError = TEXT("robot PhysicsAsset contains a body with no bone name");
				return false;
			}
			if (OutBodyIndexByBone.Contains(BodySetup->BoneName))
			{
				OutError = FString::Printf(
					TEXT("robot PhysicsAsset has duplicate body bone '%s'"), *BodySetup->BoneName.ToString());
				return false;
			}
			if (BodySetup->BoneName.ToString().Contains(TEXT(".")))
			{
				OutError = FString::Printf(
					TEXT("robot PhysicsAsset body bone '%s' must not contain '.'"), *BodySetup->BoneName.ToString());
				return false;
			}

			OutBodyIndexByBone.Add(BodySetup->BoneName, OutTopology.BodyNames.Num());
			OutTopology.BodyNames.Add(BodySetup->BoneName);
			OutTopology.BodyMotionTypes.Add(
				BodySetup->PhysicsType == PhysType_Kinematic
					? EUERLBodyMotionType::Kinematic
					: EUERLBodyMotionType::Simulated);
		}
		return true;
	}

	bool ReflectConstraintFrameAndCoords(
		const FConstraintInstance& Instance,
		FName ConstraintName,
		int32 ParentBodyIndex,
		int32 ChildBodyIndex,
		TSet<FName>& InOutJointNames,
		TArray<FUERLJointTopology>& OutJoints,
		FString& OutError)
	{
		TArray<FReflectedCoordinate> LinearCoords;
		TArray<FReflectedCoordinate> AngularCoords;
		ReflectConstraintCoordinates(Instance, LinearCoords, AngularCoords);
		const int32 TotalDof = LinearCoords.Num() + AngularCoords.Num();
		if (TotalDof == 0)
		{
			OutError = FString::Printf(
				TEXT("constraint '%s' has 0 unlocked coordinates, expected at least one"),
				*ConstraintName.ToString());
			return false;
		}
		if (LinearCoords.Num() > 1 || (!LinearCoords.IsEmpty() && !AngularCoords.IsEmpty()))
		{
			OutError = FString::Printf(
				TEXT("constraint '%s' has %d linear and %d angular unlocked coordinates; expected 1 linear or 1-3 angular"),
				*ConstraintName.ToString(), LinearCoords.Num(), AngularCoords.Num());
			return false;
		}

		const FTransform ChildFrame = Instance.GetRefFrame(EConstraintFrame::Frame1);
		const FTransform ParentFrame = Instance.GetRefFrame(EConstraintFrame::Frame2);
		if (ChildFrame.ContainsNaN() || ParentFrame.ContainsNaN()
			|| !ChildFrame.GetRotation().IsNormalized() || !ParentFrame.GetRotation().IsNormalized())
		{
			OutError = FString::Printf(
				TEXT("constraint '%s' has an invalid constraint frame"), *ConstraintName.ToString());
			return false;
		}

		const TArray<FReflectedCoordinate>& ActiveCoords = LinearCoords.IsEmpty() ? AngularCoords : LinearCoords;
		const bool bMultiDof = ActiveCoords.Num() > 1;
		for (const FReflectedCoordinate& Entry : ActiveCoords)
		{
			FUERLJointTopology Joint;
			Joint.ConstraintName = ConstraintName;
			Joint.Name = bMultiDof
				? FName(*FString::Printf(TEXT("%s_%s"), *ConstraintName.ToString(), UERLJointCoordinateName(Entry.Coordinate)))
				: ConstraintName;
			if (InOutJointNames.Contains(Joint.Name))
			{
				OutError = FString::Printf(
					TEXT("robot PhysicsAsset has duplicate joint name '%s'"), *Joint.Name.ToString());
				return false;
			}
			InOutJointNames.Add(Joint.Name);
			Joint.ParentBodyIndex = ParentBodyIndex;
			Joint.ChildBodyIndex = ChildBodyIndex;
			Joint.DegreesOfFreedom = 1;
			Joint.Coordinate = Entry.Coordinate;
			Joint.CoordinateType = Entry.CoordinateType;
			Joint.bHasPositionLimit = Entry.bHasPositionLimit;
			Joint.LowerLimit = Entry.LowerLimit;
			Joint.UpperLimit = Entry.UpperLimit;
			if (!IsFinitePositionLimit(Joint))
			{
				OutError = FString::Printf(
					TEXT("constraint '%s' has invalid position limits"), *Joint.Name.ToString());
				return false;
			}
			Joint.ChildFrame.bValid = true;
			Joint.ChildFrame.PositionMetres = ChildFrame.GetLocation() / 100.0;
			Joint.ChildFrame.Rotation = ChildFrame.GetRotation();
			Joint.ParentFrame.bValid = true;
			Joint.ParentFrame.PositionMetres = ParentFrame.GetLocation() / 100.0;
			Joint.ParentFrame.Rotation = ParentFrame.GetRotation();
			OutJoints.Add(MoveTemp(Joint));
		}
		return true;
	}

	bool ReflectSingleConstraint(
		const UPhysicsConstraintTemplate* Constraint,
		const TMap<FName, int32>& BodyIndexByBone,
		TSet<FName>& InOutConstraintNames,
		TSet<FName>& InOutJointNames,
		TArray<int32>& InOutParentJointByBody,
		FUERLRobotTopology& OutTopology,
		FString& OutError)
	{
		if (!Constraint)
		{
			OutError = TEXT("robot PhysicsAsset contains a null constraint");
			return false;
		}

		const FConstraintInstance& Instance = Constraint->DefaultInstance;
		const FName ConstraintName = Instance.JointName;
		if (ConstraintName.IsNone())
		{
			OutError = TEXT("robot PhysicsAsset contains a constraint with no joint name");
			return false;
		}
		if (InOutConstraintNames.Contains(ConstraintName))
		{
			OutError = FString::Printf(
				TEXT("robot PhysicsAsset has duplicate joint name '%s'"), *ConstraintName.ToString());
			return false;
		}
		if (ConstraintName.ToString().Contains(TEXT(".")))
		{
			OutError = FString::Printf(
				TEXT("robot PhysicsAsset joint name '%s' must not contain '.'"), *ConstraintName.ToString());
			return false;
		}
		InOutConstraintNames.Add(ConstraintName);

		const int32* ChildIndex = BodyIndexByBone.Find(Instance.ConstraintBone1);
		const int32* ParentIndex = BodyIndexByBone.Find(Instance.ConstraintBone2);
		if (!ChildIndex || !ParentIndex)
		{
			OutError = FString::Printf(
				TEXT("constraint '%s' references unknown body (child '%s', parent '%s')"),
				*ConstraintName.ToString(),
				*Instance.ConstraintBone1.ToString(),
				*Instance.ConstraintBone2.ToString());
			return false;
		}
		if (*ChildIndex == *ParentIndex)
		{
			OutError = FString::Printf(
				TEXT("constraint '%s' cannot connect a body to itself"), *ConstraintName.ToString());
			return false;
		}
		if (InOutParentJointByBody[*ChildIndex] != INDEX_NONE)
		{
			OutError = FString::Printf(
				TEXT("body '%s' has more than one parent constraint"), *Instance.ConstraintBone1.ToString());
			return false;
		}

		const int32 FirstJointIndex = OutTopology.Joints.Num();
		if (!ReflectConstraintFrameAndCoords(
			Instance, ConstraintName, *ParentIndex, *ChildIndex, InOutJointNames, OutTopology.Joints, OutError))
		{
			return false;
		}

		InOutParentJointByBody[*ChildIndex] = FirstJointIndex;
		return true;
	}

	bool ValidateTreeRootAndConnectivity(
		const TArray<int32>& ParentJointByBody,
		FUERLRobotTopology& InOutTopology,
		FString& OutError)
	{
		TArray<int32> RootCandidates;
		for (int32 BodyIndex = 0; BodyIndex < ParentJointByBody.Num(); ++BodyIndex)
		{
			if (ParentJointByBody[BodyIndex] == INDEX_NONE)
			{
				RootCandidates.Add(BodyIndex);
			}
		}
		if (RootCandidates.Num() != 1)
		{
			OutError = FString::Printf(
				TEXT("robot PhysicsAsset must have exactly one topology root, found %d"), RootCandidates.Num());
			return false;
		}
		InOutTopology.RootBodyIndex = RootCandidates[0];

		TArray<bool> Reachable;
		Reachable.Init(false, InOutTopology.BodyNames.Num());
		TArray<int32> Pending;
		Pending.Add(InOutTopology.RootBodyIndex);
		while (Pending.Num() > 0)
		{
			const int32 BodyIndex = Pending.Pop(EAllowShrinking::No);
			if (Reachable[BodyIndex])
			{
				continue;
			}
			Reachable[BodyIndex] = true;
			for (const FUERLJointTopology& Joint : InOutTopology.Joints)
			{
				if (Joint.ParentBodyIndex == BodyIndex && !Reachable[Joint.ChildBodyIndex])
				{
					Pending.Add(Joint.ChildBodyIndex);
				}
			}
		}
		for (int32 BodyIndex = 0; BodyIndex < Reachable.Num(); ++BodyIndex)
		{
			if (!Reachable[BodyIndex])
			{
				OutError = FString::Printf(
					TEXT("robot PhysicsAsset body '%s' is disconnected from the topology root"),
					*InOutTopology.BodyNames[BodyIndex].ToString());
				return false;
			}
		}
		return true;
	}

	bool ValidateKinematicRootAndBase(FUERLRobotTopology& InOutTopology, FString& OutError)
	{
		int32 KinematicBodyCount = 0;
		for (int32 BodyIndex = 0; BodyIndex < InOutTopology.BodyMotionTypes.Num(); ++BodyIndex)
		{
			if (InOutTopology.BodyMotionTypes[BodyIndex] == EUERLBodyMotionType::Kinematic)
			{
				++KinematicBodyCount;
			}
		}
		if (KinematicBodyCount > 1
			|| (KinematicBodyCount == 1
				&& InOutTopology.BodyMotionTypes[InOutTopology.RootBodyIndex] != EUERLBodyMotionType::Kinematic))
		{
			OutError = TEXT("robot PhysicsAsset allows only one kinematic body and it must be the topology root");
			return false;
		}
		InOutTopology.bFixedBase =
			InOutTopology.BodyMotionTypes[InOutTopology.RootBodyIndex] == EUERLBodyMotionType::Kinematic;
		return true;
	}
}

bool ReflectPhysicsAssetTopology(
	const UPhysicsAsset* PhysicsAsset,
	FUERLRobotTopology& OutTopology,
	FString& OutError)
{
	using namespace UERLTopologyReflectorDetail;
	OutTopology = FUERLRobotTopology();
	OutError.Reset();

	if (!PhysicsAsset)
	{
		OutError = TEXT("robot asset has no PhysicsAsset to reflect");
		return false;
	}

	TMap<FName, int32> BodyIndexByBone;
	if (!ReflectBodySetups(PhysicsAsset->SkeletalBodySetups, OutTopology, BodyIndexByBone, OutError))
	{
		return false;
	}

	const TArray<TObjectPtr<UPhysicsConstraintTemplate>>& Constraints = PhysicsAsset->ConstraintSetup;
	if (Constraints.Num() != OutTopology.BodyNames.Num() - 1)
	{
		OutError = FString::Printf(
			TEXT("robot PhysicsAsset must have exactly one parent constraint per non-root body (bodies=%d, constraints=%d)"),
			OutTopology.BodyNames.Num(), Constraints.Num());
		return false;
	}

	TSet<FName> ConstraintNames;
	TSet<FName> JointNames;
	TArray<int32> ParentJointByBody;
	ParentJointByBody.Init(INDEX_NONE, OutTopology.BodyNames.Num());
	OutTopology.Joints.Reserve(Constraints.Num());
	for (const TObjectPtr<UPhysicsConstraintTemplate>& Constraint : Constraints)
	{
		if (!ReflectSingleConstraint(
			Constraint.Get(), BodyIndexByBone, ConstraintNames, JointNames, ParentJointByBody, OutTopology, OutError))
		{
			return false;
		}
	}

	if (!ValidateTreeRootAndConnectivity(ParentJointByBody, OutTopology, OutError)
		|| !ValidateKinematicRootAndBase(OutTopology, OutError))
	{
		return false;
	}

	CanonicalizeTopology(OutTopology);

	UE_LOG(LogUERLRobot, Log,
		TEXT("reflected robot topology: %d bodies, %d joints, root=%d, fixed_base=%s"),
		OutTopology.BodyNames.Num(), OutTopology.Joints.Num(), OutTopology.RootBodyIndex,
		OutTopology.bFixedBase ? TEXT("true") : TEXT("false"));
	return true;
}

bool FUERLTopologyReflector::ReflectSkeletalMesh(
	const USkeletalMesh* SkeletalMesh,
	FUERLRobotTopology& OutTopology,
	FString& OutError)
{
	if (!SkeletalMesh)
	{
		OutError = TEXT("robot asset is not a SkeletalMesh");
		return false;
	}
	if (!ReflectPhysicsAssetTopology(SkeletalMesh->GetPhysicsAsset(), OutTopology, OutError))
	{
		return false;
	}
	return UERLTopologyReflectorDetail::ReflectDefaultPositions(*SkeletalMesh, OutTopology, OutError);
}
