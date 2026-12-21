# Setting up the simulation environment for the project.
# Setup: pip install -r requirements.txt
"""
Obstacle-avoidance environment for RL (Gymnasium + Pygame).

The car always sits in the centre of a 3x3 grid, facing up.
Each step, there may be an obstacle in the square ahead of it.
The agent picks FORWARD, LEFT or RIGHT and gets a reward.

    Observation: 0 = path clear, 1 = obstacle ahead
    Actions:     0 = FORWARD, 1 = LEFT, 2 = RIGHT

Usage:
    ObstacleGridEnv(render_mode="human")  -> pops up a window, for watching
    ObstacleGridEnv()                     -> no drawing, for fast training
"""

import math

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame


class ObstacleGridEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    ACTIONS = {0: "FORWARD", 1: "LEFT", 2: "RIGHT"}

    # Rewards (placeholders, tune them as a team)
    R_CRASH = -10.0          # forward into an obstacle (ends the episode)
    R_FORWARD_CLEAR = 1.0    # forward when the path is clear
    R_AVOID = 1.0            # turning when there is an obstacle
    R_NEEDLESS_TURN = -0.1   # turning when the path is clear

    def __init__(self, render_mode=None, obstacle_prob=0.5, max_steps=50, cell_size=150):
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.obstacle_prob = obstacle_prob
        self.max_steps = max_steps
        self.cell = cell_size

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Discrete(2)

        # Pygame objects are created only when rendering is used
        self.window = None
        self.clock = None
        self.font = None

    # ------------------------------------------------------------------ #
    # Core RL API
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.total_reward = 0.0
        self.last_action = None
        self.last_reward = 0.0
        self.obstacle = bool(self.np_random.random() < self.obstacle_prob)

        if self.render_mode == "human":
            self._render_frame()
        return int(self.obstacle), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.steps += 1
        terminated = False

        if action == 0:  # FORWARD
            if self.obstacle:
                reward = self.R_CRASH
                terminated = True
            else:
                reward = self.R_FORWARD_CLEAR
        else:  # LEFT or RIGHT
            reward = self.R_AVOID if self.obstacle else self.R_NEEDLESS_TURN

        truncated = self.steps >= self.max_steps
        self.last_action = action
        self.last_reward = reward
        self.total_reward += reward

        info = {
            "obstacle_was_ahead": self.obstacle,
            "action_name": self.ACTIONS[action],
            "total_reward": self.total_reward,
        }

        # Draw the situation the agent just reacted to
        if self.render_mode == "human":
            self._render_frame()
            print(
                f"step {self.steps:3d} | obstacle: {'YES' if self.obstacle else 'no '} | "
                f"action: {self.ACTIONS[action]:7s} | reward: {reward:+5.1f} | "
                f"total: {self.total_reward:+6.1f}"
            )

        # Next situation
        if not terminated:
            self.obstacle = bool(self.np_random.random() < self.obstacle_prob)

        return int(self.obstacle), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()
        if self.render_mode == "human":
            self._render_frame()

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None

    # ------------------------------------------------------------------ #
    # Drawing
    # ------------------------------------------------------------------ #
    def _render_frame(self):
        cs = self.cell
        grid_px = 3 * cs
        panel_h = 70
        size = (grid_px, grid_px + panel_h)

        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.set_caption("Obstacle avoidance - RL")
            self.window = pygame.display.set_mode(size)
        if self.clock is None:
            self.clock = pygame.time.Clock()
        if self.font is None:
            pygame.font.init()
            self.font = pygame.font.SysFont(None, 24)

        # Keep the window responsive; closing it just stops the drawing
        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    self.render_mode = None
                    return None

        canvas = pygame.Surface(size)
        canvas.fill((255, 235, 190))
        black = (20, 20, 20)

        # Dashed grid lines
        for i in (1, 2):
            self._dashed_line(canvas, black, (i * cs, 0), (i * cs, grid_px))
            self._dashed_line(canvas, black, (0, i * cs), (grid_px, i * cs))

        # Obstacle in the square ahead (top-middle)
        if self.obstacle:
            obs_rect = pygame.Rect(cs + 0.2 * cs, 0.2 * cs, 0.6 * cs, 0.6 * cs)
            pygame.draw.rect(canvas, (150, 150, 150), obs_rect)
            pygame.draw.rect(canvas, black, obs_rect, 3)

        # Car in the centre square, with four wheels
        body = pygame.Rect(cs + 0.3 * cs, cs + 0.25 * cs, 0.4 * cs, 0.5 * cs)
        pygame.draw.rect(canvas, (255, 245, 220), body)
        pygame.draw.rect(canvas, black, body, 4)
        ww, wh = 0.09 * cs, 0.14 * cs
        for wx in (body.left - ww, body.right):
            for wy in (body.top + 0.05 * cs, body.bottom - 0.05 * cs - wh):
                pygame.draw.rect(canvas, black, pygame.Rect(wx, wy, ww, wh), 2)

        # Arrow showing the chosen action, green if rewarded, red if punished
        if self.last_action is not None:
            cx, cy = body.center
            direction = {0: (0, -1), 1: (-1, 0), 2: (1, 0)}[self.last_action]
            color = (30, 160, 60) if self.last_reward > 0 else (200, 40, 40)
            self._arrow(canvas, color, (cx, cy), direction, 0.5 * cs)

        # Info panel at the bottom
        pygame.draw.rect(canvas, (245, 245, 245), pygame.Rect(0, grid_px, grid_px, panel_h))
        action_txt = self.ACTIONS[self.last_action] if self.last_action is not None else "-"
        line1 = f"Step {self.steps}   Obstacle: {'YES' if self.obstacle else 'no'}   Action: {action_txt}"
        line2 = f"Reward: {self.last_reward:+.1f}   Total: {self.total_reward:+.1f}"
        canvas.blit(self.font.render(line1, True, black), (10, grid_px + 10))
        canvas.blit(self.font.render(line2, True, black), (10, grid_px + 38))

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), (1, 0, 2))

    @staticmethod
    def _dashed_line(surf, color, start, end, dash=14, gap=10, width=2):
        x1, y1 = start
        x2, y2 = end
        length = math.hypot(x2 - x1, y2 - y1)
        dx, dy = (x2 - x1) / length, (y2 - y1) / length
        pos = 0.0
        while pos < length:
            seg_end = min(pos + dash, length)
            pygame.draw.line(
                surf, color,
                (x1 + dx * pos, y1 + dy * pos),
                (x1 + dx * seg_end, y1 + dy * seg_end),
                width,
            )
            pos += dash + gap

    @staticmethod
    def _arrow(surf, color, start, direction, length, width=6, head=16):
        dx, dy = direction
        end = (start[0] + dx * length, start[1] + dy * length)
        pygame.draw.line(surf, color, start, end, width)
        px, py = -dy, dx  # perpendicular
        tip = end
        left = (end[0] - dx * head + px * head * 0.7, end[1] - dy * head + py * head * 0.7)
        right = (end[0] - dx * head - px * head * 0.7, end[1] - dy * head - py * head * 0.7)
        pygame.draw.polygon(surf, color, [tip, left, right])


# ---------------------------------------------------------------------- #
# Quick demo with a random agent. For training, create the env with
# render_mode=None so nothing is drawn and it runs at full speed.
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    env = ObstacleGridEnv(render_mode="human")
    obs, info = env.reset(seed=0)
    for _ in range(40):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print("--- episode over, resetting ---")
            obs, info = env.reset()
    env.close()
