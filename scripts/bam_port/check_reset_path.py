"""mjlab 1.6 only: a reset-initialization call must not touch the other environments.

mjlab 1.6 calls BamActuator.compute() right after a reset with cmd.reset_env_ids set
(Entity.write_data_to_sim(env_ids)). This script steps 4 pendulums, resets env 1 only,
and checks that dof_frictionloss and the voltage-drop state of envs 0, 2, 3 are unchanged.

    PYTHONPATH=third_party python check_reset_path.py
"""

import torch

from bam.mjlab import Simulator

log = {"dt": 0.005, "mass": 0.5, "arm_mass": 0.0, "length": 0.15, "kp": 400, "vin": 7.4}
sim_wrap = Simulator(motor_name="xl330", model="m6")
scene, sim, entity, act, _ = sim_wrap._build(log, num_envs=4, dt=0.005)
sim.reset()
scene.reset()
sim.forward()

goal = torch.tensor([[1.0], [-1.0], [0.5], [1.5]], device=sim_wrap.device)
for _ in range(50):
    entity.set_joint_position_target(goal)
    scene.write_data_to_sim()
    sim.step()
    scene.update(dt=0.005)

fl_before = sim.model.dof_frictionloss[:, act._dof_ids].clone()
prev_before = act._prev_motor_torque.clone()

env_ids = torch.tensor([1], device=sim_wrap.device)
entity.reset(env_ids)
act.reset(env_ids)
entity.write_data_to_sim(env_ids=env_ids)  # the 1.6 reset path -> compute(reset_env_ids=[1])

fl_after = sim.model.dof_frictionloss[:, act._dof_ids]
prev_after = act._prev_motor_torque
others = [0, 2, 3]
ok_fl = torch.equal(fl_before[others], fl_after[others])
ok_prev = torch.equal(prev_before[others], prev_after[others])
print(f"frictionloss before: {fl_before.flatten().tolist()}")
print(f"frictionloss after : {fl_after.flatten().tolist()}")
print(f"other envs' frictionloss unchanged: {ok_fl}")
print(f"other envs' voltage-drop state unchanged: {ok_prev}")
print("PASS" if ok_fl and ok_prev else "FAIL")
