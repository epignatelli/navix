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

import jax
import jax.numpy as jnp
import pytest

import navix as nx
from navix.entities import Entities


@pytest.mark.parametrize(
    "action_set", [nx.actions.MINIGRID_ACTION_SET, nx.actions.COMPLETE_ACTION_SET]
)
def test_go_to_door_done_and_toggle(action_set):
    env = nx.make("Navix-GoToDoor-5x5-v0", action_set=action_set)
    ts = env.reset(jax.random.PRNGKey(0))
    target = ts.state.mission[0].position
    # All four doors are centred on the walls of the 5x5 room.
    adjacent = jnp.clip(target, 1, 3)
    facing = next(
        d
        for d in range(4)
        if jnp.array_equal(nx.grid.translate(adjacent, jnp.asarray(d)), target)
    )
    step = jax.jit(env.step)

    def check(position, direction, action, reward, terminated):
        player = ts.state.get_player().replace(
            position=position, direction=jnp.asarray(direction)
        )
        state = ts.state.replace(
            entities={**ts.state.entities, Entities.PLAYER: player[None]}
        )
        result = step(ts.replace(state=state), action_set.index(action))
        assert result.reward == reward
        assert result.is_termination() == terminated

    check(adjacent, (facing + 1) % 4, nx.actions.rotate_ccw, 0, False)
    check(adjacent, (facing + 2) % 4, nx.actions.done, 1, True)
    check(jnp.array([2, 2]), facing, nx.actions.done, 0, True)
    if action_set is nx.actions.COMPLETE_ACTION_SET:
        check(adjacent, facing, nx.actions.left, 0, False)
    toggle = nx.actions.toggle if nx.actions.toggle in action_set else nx.actions.open
    check(adjacent, facing, toggle, 0, True)
    check(jnp.array([2, 2]), facing, toggle, 0, True)
