"""
Obstacle-avoidance simulation: a car in the centre of a 3x3 grid, facing up.

INPUTS
    obstacle : bool   True if there is an obstacle in the square above the car
    action   : str    decision of the RL model: "up", "right", "left" or "down"

OUTPUTS
    reward   : float  how good the action was (the RL model learns from this)
    crashed  : bool   True if the car drove into the obstacle

Setup: pip install -r requirements.txt
"""
import random

import pygame

SHOW_GRAPHICS = True  # True: show the window, False: no window (fast, for training)

# Each action and its direction (x, y) on the screen; y points down in pygame
ACTIONS = {"up": (0, -1), "right": (1, 0), "left": (-1, 0), "down": (0, 1)}
CELL = 150  # size of one grid square, in pixels

# Reward table: one row per situation, one column per action (same order as ACTIONS)
#              up    right   left   down
REWARDS = [[  1.0,  -0.1,  -0.1,  -0.2],   # row 0: path clear
           [-10.0,   1.0,   1.0,   -0.1]]   # row 1: obstacle ahead


def simulate(obstacle, action):
    """Apply the action and return (reward, crashed)."""
    reward = REWARDS[int(obstacle)][list(ACTIONS).index(action)]
    crashed = obstacle and action == "up"  # only driving into the obstacle is a crash
    return reward, crashed


def draw(screen, obstacle, action, reward):
    """Draw the grid, the car, the obstacle and an arrow for the action."""
    screen.fill("moccasin")
    for i in (1, 2):
        pygame.draw.line(screen, "black", (i * CELL, 0), (i * CELL, 3 * CELL))
        pygame.draw.line(screen, "black", (0, i * CELL), (3 * CELL, i * CELL))
    if obstacle:
        pygame.draw.rect(screen, "gray", (1.2 * CELL, 0.2 * CELL, 0.6 * CELL, 0.6 * CELL))
    pygame.draw.rect(screen, "blue", (1.3 * CELL, 1.25 * CELL, 0.4 * CELL, 0.5 * CELL))

    # Arrow (line with a round tip): green = good action, red = bad action
    dx, dy = ACTIONS[action]
    color = "green" if reward > 0 else "red"
    center = (1.5 * CELL, 1.5 * CELL)
    tip = (center[0] + 0.6 * CELL * dx, center[1] + 0.6 * CELL * dy)
    pygame.draw.line(screen, color, center, tip, 6)
    pygame.draw.circle(screen, color, tip, 12)
    pygame.display.flip()


if __name__ == "__main__":  # demo: random obstacles and random actions (syntax meaning: only run this part if I run this file directly.)
    if SHOW_GRAPHICS:
        pygame.init()
        screen = pygame.display.set_mode((3 * CELL, 3 * CELL))
    for _ in range(40):
        if SHOW_GRAPHICS and pygame.event.get(pygame.QUIT):  # window was closed
            break
        obstacle = random.random() < 0.5
        action = random.choice(list(ACTIONS))  # replace with the RL model's decision
        reward, crashed = simulate(obstacle, action)
        print(f"obstacle={obstacle}  action={action}  reward={reward}  crashed={crashed}")
        if SHOW_GRAPHICS:
            draw(screen, obstacle, action, reward)
            pygame.time.wait(500)
    pygame.quit()
