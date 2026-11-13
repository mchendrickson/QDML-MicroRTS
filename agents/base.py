"""Abstract base class that every Python MicroRTS agent inherits from."""
from abc import ABC, abstractmethod  # Tools for defining abstract classes and methods

import numpy as np  # Array maths for observations, masks and actions

# The agent's action for ONE map cell has 7 components, each picked from its own discrete range:
#   [0] action type        6 options: 0=NOOP, 1=move, 2=harvest, 3=return, 4=produce, 5=attack
#   [1] move direction     4 options: 0=north, 1=east, 2=south, 3=west
#   [2] harvest direction  4 options: direction of the resource to harvest from
#   [3] return direction   4 options: direction of the base to return resources to
#   [4] produce direction  4 options: direction to place the newly produced unit/building
#   [5] produce unit type  7 options: 0=resource, 1=base, 2=barracks, 3=worker, 4=light, 5=heavy, 6=ranged
#   [6] attack target     49 options: a cell in the 7x7 square centred on the unit, index = (dy+3)*7 + (dx+3)
# The action mask concatenates the masks of all 7 components (6+4+4+4+4+7+49 = 78 values per cell).
# np.cumsum(...)[:-1] gives the boundaries [6, 10, 14, 18, 22, 29] used to split that 78-long vector back apart.
ACTION_SPLITS = np.cumsum([6, 4, 4, 4, 4, 7, 49])[:-1]


class Agent(ABC):
    """
    Base class for Python agents. Game._choose_actions() calls act(obs, mask) once per game step.

    To make a new agent, subclass this and implement act(). It can't be instantiated until act() exists.
    """

    @staticmethod
    def split_mask(cell_mask):
        """Split one cell's 78-long mask into its 7 component masks (in the order listed above)."""
        return np.split(cell_mask, ACTION_SPLITS)
    
    @staticmethod
    def is_py(player):
        """
        Return True if the given player is a Python agent (subclass of Agent), rather than a Java bot.
        
        Note that this will (by design) return true for a Java bot wrapped in JavaBotAgent.
        """
        return isinstance(player, Agent)
    
    @staticmethod
    def name(player):
        """
        Readable name for a player: the Java bot's function name or the Python agent's class name.
        """
        return getattr(player, "__name__", type(player).__name__)
    
    
    @abstractmethod
    def act(self, obs, mask):
        """
        Choose this player's action for one game step.

        Input:  obs  - int array of shape (16, 16, 27): for every cell, a one-hot encoding of hit points (5),
                        resources (5), owner (3: none/this player/opponent), unit type (8: none + 7 types)
                        and current unit action (6).
                mask - int array of shape (num_cells, 78); 1 = that option is currently legal for this player.
        Output: int32 array of shape (num_cells * 7,), i.e. 7 action components for every cell.
                Cells that don't hold one of this player's units are ignored by the env.
        """
        pass
