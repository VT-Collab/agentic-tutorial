"""Agentic policies on Push-T: Steps 1 to 6 of the tutorial, the paper's code in one script.
https://collab.me.vt.edu/agentic-tutorial/tutorial/

Setup (Python 3.12):
    pip install gym-pusht==0.1.8 imageio==2.38.2
    pip install torch==2.15.0 transformers==5.23.0
Run: python agentic_policy.py    (prints each decision, saves agentic_policy.gif)

Another model: set MODEL to a chat model on Hugging Face that writes tool calls
(e.g. "Qwen/Qwen3-4B"). For a model behind an API (OpenAI-compatible, Ollama),
rewrite pi() alone: it gets the task, the prompt, the context and the tools,
and returns the model's text. execute() runs the JSON tool call in that text.
"""


# ---- 1 Introduction ----------------------------------------------------------
import json, os
os.environ["SDL_VIDEODRIVER"] = "dummy"    # render without a display
import gymnasium as gym, gym_pusht, imageio, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 0    # fixes the initial block pose and the model's sampling

sim = gym.make("gym_pusht/PushT-v0").unwrapped
sim.reset(seed=SEED)       # start the episode
frames = [sim.render()]    # one frame per control step, saved as a GIF
COM = (0, 45)              # block's centre of mass, block frame (px)

# A point of the block in the arena (px): by default its centre of mass.
def block(point=COM):
    return np.array(sim.block.local_to_world(point))

# Move the robot straight to point p. Each control step t sends one robot
# action u, a target position for the simulator's PD controller. After 8
# steps the robot is within 3 px of p.
def goto(p):
    for t in range(8):
        u = np.clip(p, 15, 497)    # stay inside the arena
        sim.step(u)
        frames.append(sim.render())

# Move the robot to point p without touching the block: circle the block
# at a safe radius, the shorter way round, and then go in.
def approach(p):
    c, robot = block(), np.array(sim.agent.position)
    start, end = (np.arctan2(*(q - c)[::-1]) for q in (robot, p))
    turn = (end - start + np.pi) % (2 * np.pi) - np.pi
    for angle in np.linspace(start, start + turn, 4):
        goto(c + 115 * np.array([np.cos(angle), np.sin(angle)]))
    goto(p)


# ---- 3 How Do Agentic Policies Work? -----------------------------------------
MODEL = "MultiverseComputingCAI/LittleLamb-ToolCalling"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model = model.to("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)

# Sample an action from the model: a_k ~ pi(. | tau, rho, h_k). The task
# and the prompt form the system message, and the tokenizer adds the
# description of each tool to it. The context h = [o, a, o, ...] follows
# as messages: observations in the role "user", actions "assistant".
def pi(tau, rho, h, tools):
    messages = [{"role": "system", "content": f"{tau}\n{rho}"}]
    for i, text in enumerate(h):
        role = "assistant" if i % 2 else "user"
        messages.append({"role": role, "content": text})
    x = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt")
    x = x.to(model.device)
    y = model.generate(**x, max_new_tokens=64, do_sample=True,
                       temperature=0.7, top_p=0.8)
    reply = y[0, x["input_ids"].shape[1]:]    # drop the echoed input
    return tokenizer.decode(reply, skip_special_tokens=True).strip()

TOL = 4    # tolerance on position error (px) and angle error (deg)

# What the tools return: the block's remaining error to the goal, as JSON
# text. A helper, not a tool in T.
def observe():
    goal = sim.get_goal_pose_body(sim.goal_pose)   # the block at the goal
    dx, dy = goal.local_to_world(COM) - block()    # at the centre of mass
    deg = np.degrees(goal.angle - sim.block.angle)
    deg = (deg + 180) % 360 - 180                  # wrap to [-180, 180)
    position, angle = round(np.hypot(dx, dy)), round(abs(deg))
    return json.dumps({
        "position": {"error_px": position,
                     "within_tolerance": position < TOL,
                     "move_block_by": {"dx": round(dx), "dy": round(dy)}},
        "angle": {"error_deg": angle,
                  "within_tolerance": angle < TOL,
                  "rotate_block_by_deg": round(deg)}})

# Whether position and angle are both within tolerance.
def complete():
    o = json.loads(observe())
    return all(error["within_tolerance"] for error in o.values())

def push_block(dx: float, dy: float):
    """
    Translate the block to reduce the position error. Typically lands
    within 15 px, and it also changes the block angle by a few deg
    (occasionally up to 40). Returns the new observation.

    Args:
        dx: Signed pixels to move the block along x. For a full
            correction pass position.move_block_by.dx unchanged.
        dy: Signed pixels to move the block along y. For a full
            correction pass position.move_block_by.dy unchanged.
    """
    if complete():
        return "Refused: the task is complete, call done. " + observe()
    d = np.array([dx, dy]) + 1e-6    # the push; never exactly zero
    c = block()
    start = c - 110 * d / np.linalg.norm(d)    # 110 px behind the block
    approach(start)
    # The robot is a disc of radius 15 px. Find the fraction of the way
    # from start to c at which it touches the block.
    touch = min(shape.segment_query(tuple(start), tuple(c), 15).alpha
                for shape in sim.block.shapes)
    goto(start + touch * (c - start) + d)      # reach the block and push
    return observe()

def rotate_block(deg: float):
    """
    Rotate the block to reduce the angle error. At most 60 deg per call,
    typically achieves three quarters of the request, and it also shifts
    the block position by about 45 px. Returns the new observation.

    Args:
        deg: Signed degrees to rotate the block. For a full correction
            pass angle.rotate_block_by_deg unchanged, with the same sign.
    """
    if complete():
        return "Refused: the task is complete, call done. " + observe()
    deg = np.clip(deg, -60, 60)
    side = 60 * np.sign(deg)    # the sign picks an end of the T's bar
    reach = -15 + 100 * abs(np.radians(deg))    # how far to push it (px)
    approach(block((side, -40)))                # next to that end
    goto(block((side, reach)))                  # push it sideways
    return observe()

def done():
    """
    Declare the task complete. Call this only when position and angle are
    both within tolerance.
    """
    if not complete():
        return "Refused: the task is not complete. " + observe()
    return "Task complete."

T = [push_block, rotate_block, done]

rho = ( # the system prompt
    "You control a robot that moves a block on a table. Each turn you "
    "receive an observation with the block's remaining position error "
    "and angle error, and you call exactly one tool. The tools are "
    "imprecise and each one disturbs the other error, so read the new "
    "observation after every call and decide what to correct next. The "
    "task is complete when position and angle are both within tolerance: "
    "then call done.")

# Execute an action with the tools: o_{k+1} = Exec_T(a_k). The action is
# one tool call, written as JSON. If it cannot be executed, the
# observation is an error message.
def execute(a):
    try:
        call = json.loads(a[a.find("{"):a.rfind("}") + 1])
        tool = {f.__name__: f for f in T}[call["name"]]
        return tool(**call["arguments"])
    except Exception as error:
        return (f"Error: {error!r}. Reply with exactly one tool call. "
                f"{observe()}")

tau = "Push the T-shaped block to the goal pose."    # from the user
BUDGET = 25    # model decisions per episode

h = [observe()]    # the context starts with one observation
print(f"     o: {h[0]}")
for k in range(BUDGET):
    # This small model reads only the latest observation, h[-1:]. Given
    # all of h, it repeats its previous action.
    a = pi(tau, rho, h[-1:], T)    # a_k ~ pi(. | tau, rho, h_k)
    o = execute(a)                 # o_{k+1} = Exec_T(a_k)
    h += [a, o]                    # h_{k+1} = (h_k, a_k, o_{k+1})
    print(f"[{k:02d}] a: {' '.join(a.split())}\n     o: {o}")
    if o == "Task complete.": break    # done was accepted

ended = o == "Task complete."
print("Ended by the model." if ended else "The budget ran out.")
print(f"Goal coverage {sim._get_coverage():.2f}.")
imageio.mimsave("agentic_policy.gif", frames, fps=10, loop=0)
