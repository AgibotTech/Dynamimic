SUBSTEPS = 4
NUM_J = 29
NV = 35
INV_DIM = 71
XI_DIM = 33
CONTROL_DT = 0.02
CONTACT_BODIES = (
  "left_ankle_roll_Link", "right_ankle_roll_Link",
  "left_wrist_yaw_Link", "right_wrist_yaw_Link",
  "left_wrist_roll_Link", "right_wrist_roll_Link",
  "left_knee_Link", "right_knee_Link", "left_elbow_Link", "right_elbow_Link",
  "left_hip_yaw_Link", "right_hip_yaw_Link", "left_hip_roll_Link", "right_hip_roll_Link", "torso_Link",
)
CONTACT_GROUPS = CONTACT_BODIES + ("robot",)
CONTACT_GROUP_DIM = 13
CONTACT_DIM = SUBSTEPS * len(CONTACT_GROUPS) * CONTACT_GROUP_DIM
FEET = CONTACT_BODIES[:2]
FOOT_FEAT = 7
WRENCH = 6
TORQUE_ARM_FOOT = (0.08, 0.15, 0.10)
TORQUE_ARM_POINT = (0.05, 0.05, 0.05)
