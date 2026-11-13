"""
Wraps a Java bot as a Python agent, so it can play player 0 against a Python agent (the env only seats Java
bots as player 1). Game._init_agents() does the wrapping automatically.
"""

import numpy as np  # Array maths for building the action

from agents.base import Agent  # The abstract base class every agent inherits from
from microrts_java import encode_unit_action, game_state  # Read the game state and convert Java actions


class JavaBotAgent(Agent):
    """Each step, asks the Java bot what to do and passes its actions on through the env."""

    def __init__(self, bot, client, utt, player):
        # TODO: This class should be refactored to implement bind(), so it is consistent with other
        # Agent subclasses. This class' init method currently does what it should do in bind().

        self.ai = bot(utt)  # The Java AI, built the same way the env builds its own bots
        self.client = client  # Java game client, to read the current game state from
        self.player = player  # Which player the bot controls
        self.radius = client.maxAttackRadius // 2  # Attack square half-width (client stores the width, 7)

    def act(self, obs, mask):
        """See Agent.act. obs and mask are unused: the Java bot reads the game state directly."""
        gs = game_state(self.client)
        width = gs.getPhysicalGameState().getWidth()
        action = np.zeros((mask.shape[0], 7), dtype=np.int32)  # Default every cell to NOOP
        for pair in self.ai.getAction(self.player, gs).getActions():  # (unit, UnitAction) pairs the bot chose
            unit, ua = pair.m_a, pair.m_b
            action[unit.getY() * width + unit.getX()] = encode_unit_action(unit, ua, self.radius)
        return action.reshape(-1)  # Flatten to (256*7 = 1792,)
