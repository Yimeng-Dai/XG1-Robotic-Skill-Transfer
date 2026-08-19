from pathlib import Path
import time

import mujoco
import mujoco.viewer


# Official SO-101 MuJoCo model
MODEL_PATH = (
    Path.home()
    / "Documents"
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
    / "scene.xml"
)

print("Loading model:")
print(MODEL_PATH)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)


# SO-101 actuators
ACTUATORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


# Find actuator IDs automatically
actuator_ids = {}

for name in ACTUATORS:
    actuator_ids[name] = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )

print("\nDetected actuators:")

for name, actuator_id in actuator_ids.items():
    print(name, "->", actuator_id)


def step_simulation(viewer, duration):
    """Run the simulation for a period of time."""

    start_time = time.time()

    while viewer.is_running() and time.time() - start_time < duration:

        step_start = time.time()

        mujoco.mj_step(model, data)
        viewer.sync()

        remaining = model.opt.timestep - (time.time() - step_start)

        if remaining > 0:
            time.sleep(remaining)


def move_joint(viewer, joint_name, target, duration=1.5):
    """Move one actuator smoothly to a target position."""

    actuator_id = actuator_ids[joint_name]

    start_position = data.ctrl[actuator_id]

    steps = max(1, int(duration / model.opt.timestep))

    print(f"Moving {joint_name}: {start_position:.2f} -> {target:.2f}")

    for i in range(steps):

        if not viewer.is_running():
            return

        alpha = (i + 1) / steps

        data.ctrl[actuator_id] = (
            start_position
            + alpha * (target - start_position)
        )

        mujoco.mj_step(model, data)
        viewer.sync()

        time.sleep(model.opt.timestep)


# Start MuJoCo viewer
with mujoco.viewer.launch_passive(model, data) as viewer:

    print("\nStarting automatic SO-101 joint test...\n")

    # Initial neutral position
    data.ctrl[:] = 0.0
    step_simulation(viewer, 1.5)

    # 1. Shoulder pan
    move_joint(viewer, "shoulder_pan", 0.35)
    move_joint(viewer, "shoulder_pan", -0.35)
    move_joint(viewer, "shoulder_pan", 0.0)

    # 2. Shoulder lift
    move_joint(viewer, "shoulder_lift", -0.30)
    move_joint(viewer, "shoulder_lift", 0.0)

    # 3. Elbow
    move_joint(viewer, "elbow_flex", 0.40)
    move_joint(viewer, "elbow_flex", 0.0)

    # 4. Wrist flex
    move_joint(viewer, "wrist_flex", 0.30)
    move_joint(viewer, "wrist_flex", 0.0)

    # 5. Wrist roll
    move_joint(viewer, "wrist_roll", 0.50)
    move_joint(viewer, "wrist_roll", 0.0)

    # 6. Gripper
    move_joint(viewer, "gripper", 1.0)
    move_joint(viewer, "gripper", 0.0)

    print("\nAutomatic joint test completed.")

    # Keep viewer open briefly
    step_simulation(viewer, 3.0)