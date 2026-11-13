The robot finished the sub-task "$skill" (part of "$task"). Interaction history:
$history

Think step by step about what in this history would generalize to other tasks and scenes, then output JSON with:
- "task_knowledge": constraints or user preferences learned (list of short strings; empty if none)
- "variables": skill parameters worth reusing, e.g. offsets or approach heights (object; empty if none)
- "code": the final code that worked
- "object_state": short updates to object states, e.g. {"red cube": "on blue cube"}
Put the JSON last, after your reasoning.
MODE: droc_extract
TASK: $skill
