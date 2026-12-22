"""
Tabular SARSA agent for the obstacle simulation in simulation.py.

State  s : 0 = path clear, 1 = obstacle ahead   (the `obstacle` input, as a number)
Action a : 0 = up, 1 = right, 2 = left, 3 = down (index into ACTIONS)

Run: python sarsa.py
"""
import numpy as np
import pygame

from simulation import ACTIONS, CELL, draw, simulate

ALPHA = 0.1          # learning rate: how far each update moves a Q value
GAMMA = 0.5          # discount: how much future rewards count (low, as the next situation is random)
EPSILON = 0.1        # exploration: chance of picking a random action
EPISODES = 1000      # number of training episodes
MAX_STEPS = 20       # an episode ends after a crash, or after this many steps
OBSTACLE_PROB = 0.5  # chance that an obstacle appears at each step

NAMES = list(ACTIONS)  # ["up", "right", "left", "down"]
rng = np.random.default_rng()


def choose(Q, s, epsilon):
    """Epsilon-greedy: a random action with chance epsilon, otherwise the best known one."""
    if rng.random() < epsilon:
        return int(rng.integers(len(NAMES)))
    return int(np.argmax(Q[s]))


def run_episode(Q, epsilon, learn, screen=None):
    """Play one episode and return its total reward. If learn is True, update Q."""
    s = int(rng.random() < OBSTACLE_PROB)  # first situation
    a = choose(Q, s, epsilon)              # first action
    total = 0.0
    for _ in range(MAX_STEPS):
        r, done = simulate(bool(s), NAMES[a])   # 1. do action a in state s, get reward r
        total += r
        if screen:                              # (demo only) show the step
            pygame.event.pump()                 # keeps the window responsive
            draw(screen, bool(s), NAMES[a], r)
            print(f"obstacle={bool(s)}  action={NAMES[a]}  reward={r}")
            pygame.time.wait(300)
        s2 = int(rng.random() < OBSTACLE_PROB)  # 2. see the next situation s2
        a2 = choose(Q, s2, epsilon)             # 3. pick the next action a2 now (this makes it SARSA)
        if learn:                               # 4. move Q[s,a] toward r + gamma * Q[s2,a2]
            Q[s, a] += ALPHA * (r + GAMMA * Q[s2, a2] * (not done) - Q[s, a])
        if done:                                # crashed: the episode is over
            break
        s, a = s2, a2                           # 5. the next step starts from s2, a2
    return total


if __name__ == "__main__":
    Q = np.zeros((2, len(NAMES)))  # Q-table: one row per state, one column per action
    rewards = []
    for ep in range(1, EPISODES + 1):  # training: no graphics, so it is fast
        rewards.append(run_episode(Q, EPSILON, learn=True))
        if ep % 100 == 0:
            print(f"episode {ep:4d} | average reward of last 100: {np.mean(rewards[-100:]):6.2f}")

    pygame.init()  # demo: 3 episodes with the window, best action only (epsilon = 0)
    screen = pygame.display.set_mode((3 * CELL, 3 * CELL))
    for ep in range(1, 4):
        print(f"\n--- demo episode {ep} ---")
        print(f"total reward: {run_episode(Q, 0.0, learn=False, screen=screen)}")
    pygame.quit()

    # Final Q-table, printed last so it stays visible in the terminal
    print("\nFinal Q-table" + " " * 4 + "".join(f"{n:>8}" for n in NAMES))
    for s, label in enumerate(["clear", "obstacle"]):
        print(f"{label:<17}" + "".join(f"{q:8.2f}" for q in Q[s]))
