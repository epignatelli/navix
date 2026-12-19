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

"""MiniGrid's GoToDoor environment - signal `done` at the named coloured door.

See the environment class in this module for the task, layout and
reward/termination details.
"""


from __future__ import annotations
from functools import partial
from typing import Union

import jax
import jax.numpy as jnp
from jax import Array

from navix import observations

from .. import actions, events, rewards, terminations
from ..components import EMPTY_POCKET_ID
from ..entities import Entities, Door, Player
from ..states import State, Event
from ..grid import random_colour, random_directions
from ..rendering.cache import RenderingCache
from .environment import Environment, Timestep
from .registry import register_env


class GoToDoor(Environment):
    """`Navix-GoToDoor-*`. A room with a coloured `Door` on each of the
    four walls; one is named in `State.mission`. The agent succeeds by
    signalling `done` next to the target door, regardless of facing. Any
    `done` or `toggle` ends the episode. Door positions and colours
    and the room size are randomised each reset."""

    def _reset(self, key: Array, cache: Union[RenderingCache, None] = None) -> Timestep:
        # map
        grid = jnp.zeros((self.height, self.width), dtype=jnp.int32)

        k1, k2, k3, k4, k5, k6 = jax.random.split(key, num=6)
        room_height = jax.random.randint(k1, (), minval=5, maxval=self.height)
        room_width = jax.random.randint(k1, (), minval=5, maxval=self.width)

        # set wall on grid
        grid = grid.at[jnp.asarray([0, room_height - 1])].set(-1)
        grid = grid.at[:, jnp.asarray([0, room_width - 1])].set(-1)

        # player
        player_row = jax.random.randint(k2, (), minval=1, maxval=room_height - 1)
        player_col = jax.random.randint(k3, (), minval=1, maxval=room_width - 1)
        player_pos = jnp.asarray([player_row, player_col])
        direction = random_directions(k4)
        player = Player(
            position=player_pos,
            direction=direction,
            pocket=EMPTY_POCKET_ID,
        )

        # doors
        k6, k7 = jax.random.split(k5, num=2)
        rows = jax.random.randint(k6, (2,), minval=2, maxval=room_height - 2)
        cols = jax.random.randint(k7, (2,), minval=2, maxval=room_width - 2)
        positions = jnp.asarray(
            [
                [rows[0], room_width - 1],
                [room_height - 1, cols[0]],
                [rows[1], 0],
                [0, cols[1]],
            ]
        )
        colours = random_colour(key, n=4)
        open = jnp.asarray([0] * 4)
        requires = jnp.asarray([-1] * 4)
        doors = Door.create(
            position=positions, requires=requires, colour=colours, open=open
        )

        entities = {
            Entities.PLAYER: player[None],
            Entities.DOOR: doors,
        }

        idx = jax.random.randint(k6, (), minval=0, maxval=4)
        target_door = doors[idx]
        mission = Event(
            position=target_door.position,
            colour=target_door.colour,
            happened=jnp.asarray(False),
        )

        # systems
        state = State(
            key=key,
            grid=grid,
            cache=RenderingCache.init(grid),
            entities=entities,
            mission=(mission,),
        )

        return Timestep(
            t=jnp.asarray(0, dtype=jnp.int32),
            observation=self.observation_fn(state),
            action=jnp.asarray(0, dtype=jnp.int32),
            reward=jnp.asarray(0.0, dtype=jnp.float32),
            step_type=jnp.asarray(0, dtype=jnp.int32),
            state=state,
        )


def _make(size, action_set=actions.DEFAULT_ACTION_SET, **kwargs):
    # The built-in detectors use MiniGrid action IDs. In COMPLETE_ACTION_SET,
    # for example, 5 and 6 are movement, while open and done are 8 and 9.
    if action_set is not actions.DEFAULT_ACTION_SET:
        def code(act):
            if act is actions.done:
                return events.DONE_ACTION
            if act is actions.toggle or act is actions.open:
                return events.TOGGLE_ACTION
            return -1

        ids = jnp.asarray([code(act) for act in action_set])
        kwargs.setdefault(
            "reward_fn",
            lambda prev, action, state: rewards.on_door_done(prev, ids[action], state),
        )
        kwargs.setdefault(
            "termination_fn",
            lambda prev, action, state: terminations.on_door_done(prev, ids[action], state),
        )

    return GoToDoor.create(
        height=size,
        width=size,
        action_set=action_set,
        observation_fn=kwargs.pop("observation_fn", observations.symbolic),
        reward_fn=kwargs.pop("reward_fn", rewards.on_door_done),
        termination_fn=kwargs.pop("termination_fn", terminations.on_door_done),
        **kwargs,
    )


for _size in (5, 6, 8):
    register_env(f"Navix-GoToDoor-{_size}x{_size}-v0", partial(_make, _size))
