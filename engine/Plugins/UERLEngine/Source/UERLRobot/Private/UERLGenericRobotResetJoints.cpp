#include "UERLGenericRobotResetJoints.h"

#include "Components/SkeletalMeshComponent.h"
#include "PhysicsEngine/ConstraintInstance.h"

namespace
{
	bool IsBodyInSubtree(
		TConstArrayView<int32> ParentBodyIndices,
		int32 BodyIndex,
		int32 SubtreeRootBodyIndex)
	{
		for (int32 Current = BodyIndex; Current != INDEX_NONE; Current = ParentBodyIndices[Current])
		{
			if (Current == SubtreeRootBodyIndex)
			{
				return true;
			}
		}
		return false;
	}

	FVector ComputeBodyVelocityAtPoint(const FUERLGenericBodyState& Body, const FVector& WorldPoint)
	{
		return Body.LinearVelocity
			+ FVector::CrossProduct(Body.AngularVelocity, WorldPoint - Body.Transform.GetLocation());
	}

	void RebaseJointSubtreeInPlace(
		TConstArrayView<int32> ParentBodyIndices,
		int32 SubtreeRootBodyIndex,
		const FUERLGenericBodyState& TargetRoot,
		TArray<FUERLGenericBodyState>& InOutBodies)
	{
		const FUERLGenericBodyState CurrentRoot = InOutBodies[SubtreeRootBodyIndex];
		for (int32 BodyIndex = 0; BodyIndex < InOutBodies.Num(); ++BodyIndex)
		{
			if (!IsBodyInSubtree(ParentBodyIndices, BodyIndex, SubtreeRootBodyIndex))
			{
				continue;
			}
			InOutBodies[BodyIndex] = RebaseGenericBodyState(InOutBodies[BodyIndex], CurrentRoot, TargetRoot);
		}
	}

	bool ApplyChildBodyJointResets(
		const FUERLRobotResetSlotRef& Slot,
		const FUERLRobotTopology& Topology,
		TConstArrayView<int32> ParentBodyIndices,
		TConstArrayView<const FUERLResetBinding*> Bindings,
		const FUERLResetRow& Row,
		const FString& TargetType,
		TArray<FUERLGenericBodyState>& InOutBodies,
		FString& OutError)
	{
		for (const FUERLResetBinding* Binding : Bindings)
		{
			if (!ValidateGenericRobotJointReset(Slot, Topology, *Binding, Row.Values[Binding->Index], OutError))
			{
				return false;
			}
		}
		const FUERLJointTopology& PrimaryJoint = Topology.Joints[Bindings[0]->JointIndex];
		FConstraintInstance* Constraint = Slot.Component->GetConstraintInstanceByIndex(
			(*Slot.ConstraintIndices)[Bindings[0]->JointIndex]);
		const FUERLGenericBodyState& ChildBody = InOutBodies[PrimaryJoint.ChildBodyIndex];
		const FUERLGenericBodyState& ParentBody = InOutBodies[PrimaryJoint.ParentBodyIndex];

		const FTransform ChildFrame = ComposeGenericConstraintFrameWorld(
			Constraint->GetRefFrame(EConstraintFrame::Frame1),
			ChildBody.Transform);
		const FTransform ParentFrame = ComposeGenericConstraintFrameWorld(
			Constraint->GetRefFrame(EConstraintFrame::Frame2),
			ParentBody.Transform);

		if (TargetType == TEXT("joint_position"))
		{
			FTransform TargetFrame = ParentFrame;
			if (PrimaryJoint.CoordinateType == EUERLJointCoordinateType::Prismatic)
			{
				const FVector AxisWorld = ChildFrame.TransformVectorNoScale(
					GenericJointCoordinateAxis(PrimaryJoint.Coordinate)).GetSafeNormal();
				if (AxisWorld.IsNearlyZero())
				{
					OutError = FString::Printf(
						TEXT("generic Robot reset '%s' has a zero constraint axis"), *Bindings[0]->Name.ToString());
					return false;
				}
				TargetFrame.AddToTranslation(AxisWorld * static_cast<float>(Row.Values[Bindings[0]->Index] * 100.0));
			}
			else if (PrimaryJoint.CoordinateType == EUERLJointCoordinateType::Revolute)
			{
				double Swing1 = MeasureGenericJointPosition(ChildFrame, ParentFrame, EUERLJointCoordinate::Swing1);
				double Swing2 = MeasureGenericJointPosition(ChildFrame, ParentFrame, EUERLJointCoordinate::Swing2);
				double Twist = MeasureGenericJointPosition(ChildFrame, ParentFrame, EUERLJointCoordinate::Twist);
				for (const FUERLResetBinding* Binding : Bindings)
				{
					const EUERLJointCoordinate Coord = Topology.Joints[Binding->JointIndex].Coordinate;
					const double Value = Row.Values[Binding->Index];
					if (Coord == EUERLJointCoordinate::Swing1) { Swing1 = Value; }
					else if (Coord == EUERLJointCoordinate::Swing2) { Swing2 = Value; }
					else if (Coord == EUERLJointCoordinate::Twist) { Twist = Value; }
				}
				const FTransform CoordinateRotation(ComposeGenericAngularRotation(Swing1, Swing2, Twist));
				TargetFrame = CoordinateRotation * ParentFrame;
			}
			else
			{
				OutError = FString::Printf(
					TEXT("generic Robot reset '%s' has an unknown coordinate type"), *Bindings[0]->Name.ToString());
				return false;
			}
			const FTransform TargetBody = RecoverGenericBodyWorldFromConstraintFrame(
				Constraint->GetRefFrame(EConstraintFrame::Frame1),
				TargetFrame);
			FUERLGenericBodyState TargetChild;
			TargetChild.Transform = TargetBody;
			TargetChild.LinearVelocity = ChildBody.LinearVelocity;
			TargetChild.AngularVelocity = ChildBody.AngularVelocity;
			RebaseJointSubtreeInPlace(ParentBodyIndices, PrimaryJoint.ChildBodyIndex, TargetChild, InOutBodies);
			return true;
		}

		if (TargetType == TEXT("joint_velocity"))
		{
			FUERLGenericBodyState TargetChild;
			TargetChild.Transform = ChildBody.Transform;
			const FVector Anchor = (ChildFrame.GetLocation() + ParentFrame.GetLocation()) * 0.5;
			const FVector ParentAnchorVel = ComputeBodyVelocityAtPoint(ParentBody, Anchor);
			if (PrimaryJoint.CoordinateType == EUERLJointCoordinateType::Revolute)
			{
				FVector RelativeAngularVel = FVector::ZeroVector;
				for (const FUERLResetBinding* Binding : Bindings)
				{
					const EUERLJointCoordinate Coord = Topology.Joints[Binding->JointIndex].Coordinate;
					const FVector AxisWorld = ChildFrame.TransformVectorNoScale(
						GenericJointCoordinateAxis(Coord)).GetSafeNormal();
					if (AxisWorld.IsNearlyZero())
					{
						OutError = FString::Printf(
							TEXT("generic Robot reset '%s' has a zero constraint axis"), *Binding->Name.ToString());
						return false;
					}
					RelativeAngularVel += AxisWorld * static_cast<float>(Row.Values[Binding->Index]);
				}
				TargetChild.AngularVelocity = ParentBody.AngularVelocity + RelativeAngularVel;
				TargetChild.LinearVelocity = ParentAnchorVel
					+ FVector::CrossProduct(
						TargetChild.AngularVelocity,
						TargetChild.Transform.GetLocation() - Anchor);
			}
			else
			{
				const FVector AxisWorld = ChildFrame.TransformVectorNoScale(
					GenericJointCoordinateAxis(PrimaryJoint.Coordinate)).GetSafeNormal();
				if (AxisWorld.IsNearlyZero())
				{
					OutError = FString::Printf(
						TEXT("generic Robot reset '%s' has a zero constraint axis"), *Bindings[0]->Name.ToString());
					return false;
				}
				TargetChild.AngularVelocity = ParentBody.AngularVelocity;
				const FVector AnchorVelocity = ParentAnchorVel
					+ AxisWorld * static_cast<float>(Row.Values[Bindings[0]->Index] * 100.0);
				TargetChild.LinearVelocity = AnchorVelocity
					+ FVector::CrossProduct(
						TargetChild.AngularVelocity,
						TargetChild.Transform.GetLocation() - Anchor);
			}
			RebaseJointSubtreeInPlace(ParentBodyIndices, PrimaryJoint.ChildBodyIndex, TargetChild, InOutBodies);
			return true;
		}

		OutError = FString::Printf(
			TEXT("generic Robot reset '%s' has an unknown target type"), *Bindings[0]->Name.ToString());
		return false;
	}
}

bool ValidateGenericRobotJointReset(
	const FUERLRobotResetSlotRef& Slot,
	const FUERLRobotTopology& Topology,
	const FUERLResetBinding& Binding,
	double Value,
	FString& OutError)
{
	checkf(Slot.Component && Slot.ConstraintIndices, TEXT("generic Robot joint reset Slot view is incomplete"));
	if (!Topology.Joints.IsValidIndex(Binding.JointIndex)
		|| !Slot.ConstraintIndices->IsValidIndex(Binding.JointIndex))
	{
		OutError = FString::Printf(
			TEXT("generic Robot reset '%s' has an invalid joint index"), *Binding.Name.ToString());
		return false;
	}
	const FUERLJointTopology& Joint = Topology.Joints[Binding.JointIndex];
	if (Binding.TargetType == TEXT("joint_position") && Joint.bHasPositionLimit
		&& (Value < Joint.LowerLimit || Value > Joint.UpperLimit))
	{
		OutError = FString::Printf(
			TEXT("generic Robot reset '%s' is outside the reflected joint limit"), *Binding.Name.ToString());
		return false;
	}
	FConstraintInstance* Constraint = Slot.Component->GetConstraintInstanceByIndex(
		(*Slot.ConstraintIndices)[Binding.JointIndex]);
	if (!Constraint || !Topology.BodyNames.IsValidIndex(Joint.ChildBodyIndex)
		|| !Topology.BodyNames.IsValidIndex(Joint.ParentBodyIndex))
	{
		OutError = FString::Printf(
			TEXT("generic Robot reset '%s' has no valid runtime joint"), *Binding.Name.ToString());
		return false;
	}
	if (Binding.TargetType != TEXT("joint_position") && Binding.TargetType != TEXT("joint_velocity"))
	{
		OutError = FString::Printf(
			TEXT("generic Robot reset '%s' has an unknown target type"), *Binding.Name.ToString());
		return false;
	}
	if (Binding.TargetType == TEXT("joint_position")
		&& Joint.CoordinateType != EUERLJointCoordinateType::Prismatic
		&& Joint.CoordinateType != EUERLJointCoordinateType::Revolute)
	{
		OutError = FString::Printf(
			TEXT("generic Robot reset '%s' has an unknown coordinate type"), *Binding.Name.ToString());
		return false;
	}
	return true;
}

bool ApplyGenericRobotJointResetBindings(
	const FUERLRobotResetSlotRef& Slot,
	const FUERLRobotTopology& Topology,
	TConstArrayView<int32> ParentBodyIndices,
	TConstArrayView<FUERLResetBinding> ResetBindings,
	const FUERLResetRow& Row,
	const FString& TargetType,
	TArray<FUERLGenericBodyState>& InOutBodies,
	FString& OutError)
{
	if (Row.Values.IsEmpty())
	{
		return true;
	}
	int32 JointIndex = 0;
	while (JointIndex < Topology.Joints.Num())
	{
		const int32 ChildBodyIndex = Topology.Joints[JointIndex].ChildBodyIndex;
		TArray<const FUERLResetBinding*, TInlineAllocator<3>> GroupBindings;
		while (JointIndex < Topology.Joints.Num() && Topology.Joints[JointIndex].ChildBodyIndex == ChildBodyIndex)
		{
			for (const FUERLResetBinding& Binding : ResetBindings)
			{
				if (Binding.TargetType == TargetType && Binding.JointIndex == JointIndex)
				{
					GroupBindings.Add(&Binding);
				}
			}
			++JointIndex;
		}
		if (!GroupBindings.IsEmpty()
			&& !ApplyChildBodyJointResets(
				Slot, Topology, ParentBodyIndices, GroupBindings, Row, TargetType, InOutBodies, OutError))
		{
			return false;
		}
	}
	return true;
}
