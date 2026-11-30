"""Extra API text for mobile robots and scenes with things that open (added by RobotAPI.doc())."""

MOBILE_DOC = """\
Mobile base (this robot can drive; arms only reach about {reach} m from the base, so drive first):
- robot.go_to(name, standoff=None): park the base in front of an object or appliance, facing it. Returns True if it got there.
- robot.move_base(x, y, yaw): drive to a pose on the floor along a collision-free path.
- robot.get_state()["base"] -> [x, y, yaw] of the base.
"""

ARTICULATED_DOC = """\
Things that open (kind "articulated": oven, drawer, cabinet, fridge, microwave). get_object() also returns:
  handle [x,y,z], front_normal (points out of the closed front), joint ("revolute" or "prismatic"), axis,
  hinge (a point on the hinge axis, revolute only), joint_position, open_limit, open_fraction (0 closed, 1 open).
- robot.side_grasp(yaw, arm=None, pitch=0): point the tool along world direction `yaw`, tilted down by `pitch` (to grasp a handle on a front).
  close_gripper() at a handle grabs it; moving the tool then pulls the door or drawer. A drawer slides along
  front_normal; a door swings on an arc around its hinge axis. open_gripper() lets go.
"""
