"""Helpers for reading the Java side of a MicroRTS game: its game state and its unit actions."""
import numpy as np  # Array maths for building action vectors


def game_state(client):
    """The Java GameState a game client is running. Read it every step: reset() replaces it.

    The bot-vs-bot client keeps its game state private, so it's read through Java reflection.
    """
    field = client.getClass().getDeclaredField("gs")  # The client's game state field
    field.setAccessible(True)  # Allow reading it even if it's private
    return field.get(client)


def encode_unit_action(unit, ua, radius=3):
    """Convert a Java UnitAction into the 7-component action vector described in agents.base.

    radius: attack targets are a (2*radius+1)^2 square centred on the unit (3 for the env's 7x7 square).
    """
    action = np.zeros(7, dtype=np.int8)
    action_type = ua.getType()  # 0=NOOP, 1=move, 2=harvest, 3=return, 4=produce, 5=attack (same numbering as Java)
    action[0] = action_type
    if action_type in (1, 2, 3, 4):  # Move, harvest, return and produce use components 1-4 for their direction
        action[action_type] = ua.getDirection()  # 0=north, 1=east, 2=south, 3=west (same numbering as Java)
    if action_type == 4:  # Produce also records which unit type
        action[5] = ua.getUnitType().ID
    if action_type == 5:  # Attack target, as a cell of the square centred on the unit
        dx, dy = ua.getLocationX() - unit.getX(), ua.getLocationY() - unit.getY()
        action[6] = (dy + radius) * (2 * radius + 1) + (dx + radius)
    return action
