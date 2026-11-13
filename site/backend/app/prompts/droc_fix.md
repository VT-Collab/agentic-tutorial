The human corrected how the robot executes "$skill". The robot continues from where it is now; the world was not reset.
Relevant history:
$history
Correction: "$correction"
If the correction gives a vague amount ("a little", "a bit"), scale it to the object's size. Decide whether the
correction is in the world frame or relative to the object.

$api

Objects now:
$objects

Write new code for the sub-task from the current state. Reply with a single ```python block.
MODE: code
TASK: $skill
CORRECTION: $correction
