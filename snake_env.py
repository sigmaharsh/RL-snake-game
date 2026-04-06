"""
snake_env.py — Custom Snake Game Environment
State: 11-dim boolean vector
Actions: 0=straight, 1=right, 2=left (relative to current direction)
"""

import numpy as np
from collections import namedtuple
from enum import Enum

Point = namedtuple("Point", ["x", "y"])

class Direction(Enum):
    RIGHT = 0
    DOWN  = 1
    LEFT  = 2
    UP    = 3

# Clockwise rotation order
CW_ORDER = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]


class SnakeEnv:
    def __init__(self, grid_size: int = 20, max_steps_no_food: int = None):
        self.grid_size = grid_size
        self.max_steps_no_food = max_steps_no_food or grid_size * grid_size * 2
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.direction = Direction.RIGHT
        cx, cy = self.grid_size // 2, self.grid_size // 2
        self.head = Point(cx, cy)
        self.snake = [
            self.head,
            Point(cx - 1, cy),
            Point(cx - 2, cy),
        ]
        self.score = 0
        self.steps_since_food = 0
        self.total_steps = 0
        self.food = self._place_food()
        return self._get_state()

    # ------------------------------------------------------------------
    def step(self, action: int):
        """
        action: 0 = straight, 1 = turn right, 2 = turn left
        Returns: (state, reward, done)
        """
        self.total_steps += 1
        self.steps_since_food += 1

        # Resolve direction
        self.direction = self._resolve_direction(action)

        # Move head
        dx, dy = self._direction_delta(self.direction)
        new_head = Point(self.head.x + dx, self.head.y + dy)

        # Collision check
        done = self._is_collision(new_head)

        reward = 0.0
        if done:
            reward = -10.0
            return self._get_state(), reward, True

        # Check timeout (prevents infinite loops)
        if self.steps_since_food >= self.max_steps_no_food:
            return self._get_state(), -5.0, True

        self.head = new_head
        self.snake.insert(0, self.head)

        # Food
        if self.head == self.food:
            self.score += 1
            self.steps_since_food = 0
            reward = 10.0
            self.food = self._place_food()
        else:
            self.snake.pop()

        return self._get_state(), reward, False

    # ------------------------------------------------------------------
    def _get_state(self) -> np.ndarray:
        """
        11-element boolean state vector:
        [danger_straight, danger_right, danger_left,
         dir_left, dir_right, dir_up, dir_down,
         food_left, food_right, food_up, food_down]
        """
        head = self.head
        d = self.direction

        # Points in front / right / left relative to current direction
        point_straight = self._point_in_direction(head, d)
        point_right    = self._point_in_direction(head, self._turn_right(d))
        point_left     = self._point_in_direction(head, self._turn_left(d))

        state = [
            # Danger
            self._is_collision(point_straight),
            self._is_collision(point_right),
            self._is_collision(point_left),
            # Current direction
            d == Direction.LEFT,
            d == Direction.RIGHT,
            d == Direction.UP,
            d == Direction.DOWN,
            # Food location relative to head
            self.food.x < head.x,   # food left
            self.food.x > head.x,   # food right
            self.food.y < head.y,   # food up
            self.food.y > head.y,   # food down
        ]
        return np.array(state, dtype=np.float32)

    # ------------------------------------------------------------------
    def _place_food(self) -> Point:
        while True:
            x = np.random.randint(0, self.grid_size)
            y = np.random.randint(0, self.grid_size)
            pt = Point(x, y)
            if pt not in self.snake:
                return pt

    def _is_collision(self, pt: Point) -> bool:
        if pt.x < 0 or pt.x >= self.grid_size:
            return True
        if pt.y < 0 or pt.y >= self.grid_size:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def _resolve_direction(self, action: int) -> Direction:
        if action == 0:
            return self.direction
        elif action == 1:
            return self._turn_right(self.direction)
        else:
            return self._turn_left(self.direction)

    def _turn_right(self, d: Direction) -> Direction:
        return CW_ORDER[(CW_ORDER.index(d) + 1) % 4]

    def _turn_left(self, d: Direction) -> Direction:
        return CW_ORDER[(CW_ORDER.index(d) - 1) % 4]

    def _point_in_direction(self, pt: Point, d: Direction) -> Point:
        dx, dy = self._direction_delta(d)
        return Point(pt.x + dx, pt.y + dy)

    def _direction_delta(self, d: Direction):
        return {
            Direction.RIGHT: (1, 0),
            Direction.LEFT:  (-1, 0),
            Direction.UP:    (0, -1),
            Direction.DOWN:  (0, 1),
        }[d]

    # ------------------------------------------------------------------
    def render_grid(self) -> list[list[str]]:
        """Returns a 2D list of cell types: 'empty', 'head', 'body', 'food'"""
        grid = [["empty"] * self.grid_size for _ in range(self.grid_size)]
        for i, pt in enumerate(self.snake):
            if 0 <= pt.x < self.grid_size and 0 <= pt.y < self.grid_size:
                grid[pt.y][pt.x] = "head" if i == 0 else "body"
        if 0 <= self.food.x < self.grid_size and 0 <= self.food.y < self.grid_size:
            grid[self.food.y][self.food.x] = "food"
        return grid
