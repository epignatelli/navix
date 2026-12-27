# Copyright 2023 The Navix Authors.

# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at

#   http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""MiniGrid's DistShift environment - two fixed layouts to test distribution shift.

See the environment class in this module for the task, layout and
reward/termination details.
"""


from __future__ import annotations
from typing import Union

import jax.numpy as jnp
from jax import Array
from flax import struct

from navix import observations, rewards, terminations

from ..components import EMPTY_POCKET_ID
from ..entities import Entities, Goal, Lava, Player
from ..states import State
from ..grid import room
from ..rendering.cache import RenderingCache
from .environment import Environment, Timestep
from .registry import register_env


def _dist_shift_termination(prev_state: State, action: Array, state: State) -> Array:
    """End the episode on reaching the goal or stepping into lava."""
    # An empty-handed drop also records a walk-into event for the cell in
    # front of the player, even though the player stays on safe ground.
    moved = jnp.any(state.get_player().position != prev_state.get_player().position)
    goal = terminations.on_goal_reached(prev_state, action, state)
    lava = terminations.on_lava_fall(prev_state, action, state)
    return jnp.asarray(goal | (moved & lava), dtype=jnp.bool_)


class DistShift(Environment):
    """`Navix-DistShift1-v0` / `Navix-DistShift2-v0`. A small room with a
    fixed strip of `Lava` between the player (top-left) and the goal
    (top-right). The two ids differ only in where the lava's far edge
    sits (`split_lava`), so a policy that overfits the first layout fails
    on the second - the environment exists to test distribution shift.
    Nothing is randomised. By default, reaching the goal ends the episode
    with reward 1 and stepping into lava ends it with reward 0.

    Attributes:
        split_lava: `False` -> the compact `DistShift1` layout; `True` ->
            the `DistShift2` layout with the lava strip reaching further
            down.
    """

    split_lava: bool = struct.field(pytree_node=False, default=False)

    def _reset(self, key: Array, cache: Union[RenderingCache, None] = None) -> Timestep:
        # map
        grid = room(height=self.height, width=self.width)

        # goal and player
        player_pos = jnp.asarray([1, 1])
        direction = jnp.asarray(0)
        player = Player.create(
            position=player_pos,
            direction=direction,
            pocket=EMPTY_POCKET_ID,
        )
        # goal
        goal_pos = jnp.asarray([1, self.width - 2])
        goal = Goal.create(position=goal_pos, probability=jnp.asarray(1.0))

        # lava
        last_row = 5 if self.split_lava else 2
        lava_pos = jnp.asarray(
            [[1, 3], [1, 4], [1, 5], [last_row, 3], [last_row, 4], [last_row, 5]]
        )
        lava = Lava.create(lava_pos)

        entities = {
            Entities.PLAYER: player[None],
            Entities.GOAL: goal[None],
            Entities.LAVA: lava,
        }

        # systems
        state = State(
            key=key,
            grid=grid,
            cache=cache or RenderingCache.init(grid),
            entities=entities,
        )

        return Timestep(
            t=jnp.asarray(0, dtype=jnp.int32),
            observation=self.observation_fn(state),
            action=jnp.asarray(0, dtype=jnp.int32),
            reward=jnp.asarray(0.0, dtype=jnp.float32),
            step_type=jnp.asarray(0, dtype=jnp.int32),
            state=state,
        )


register_env(
    "Navix-DistShift1-v0",
    lambda *args, **kwargs: DistShift.create(
        height=7,
        width=9,
        split_lava=False,
        observation_fn=kwargs.pop("observation_fn", observations.symbolic),
        reward_fn=kwargs.pop("reward_fn", rewards.on_goal_reached),
        termination_fn=kwargs.pop("termination_fn", _dist_shift_termination),
        *args,
        **kwargs,
    ),
)
register_env(
    "Navix-DistShift2-v0",
    lambda *args, **kwargs: DistShift.create(
        height=7,
        width=9,
        split_lava=True,
        observation_fn=kwargs.pop("observation_fn", observations.symbolic),
        reward_fn=kwargs.pop("reward_fn", rewards.on_goal_reached),
        termination_fn=kwargs.pop("termination_fn", _dist_shift_termination),
        *args,
        **kwargs,
    ),
)
