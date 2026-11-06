"""The Representation interface: what the PCGRL generator builds and the edit actions it builds it with.

A representation defines a controller *structure* (e.g. an FSM graph), the discrete edit actions that change it
(e.g. add node, add edge, delete node, stop), which edits are legal in a given structure, how the generator observes
a structure, and how to encode/decode between structures and playable Controllers (agents.Controller).

Structures can be any picklable object. Treat them as immutable: apply() returns a new structure.
"""
from abc import ABC, abstractmethod


class Representation(ABC):
    """Subclasses set num_actions and obs_size and implement the abstract methods."""
    num_actions = None  # Size of the discrete edit-action space
    obs_size = None  # Length of the vector observe() returns

    @abstractmethod
    def empty(self):
        """The structure every build can start from (e.g. an FSM with only a start node)."""

    @abstractmethod
    def random(self, rng):
        """A random valid structure, for seeding the archive (Algorithm 1, line 18)."""

    def seed_structures(self):
        """"Pure" structures to seed the archive with (Algorithm 1, lines 13-16). Default: none."""
        return []

    @abstractmethod
    def apply(self, structure, action):
        """Apply edit action (an int in [0, num_actions)). Returns (new structure, stop): stop is True when the
        action ends the build. An illegal action must leave the structure unchanged rather than fail."""

    @abstractmethod
    def action_mask(self, structure):
        """bool array of shape (num_actions,): True where the edit is legal for this structure."""

    @abstractmethod
    def observe(self, structure):
        """float32 array of shape (obs_size,) describing the structure to the generator."""

    @abstractmethod
    def key(self, structure):
        """Hashable identity of a structure, e.g. for caching evaluations."""

    @abstractmethod
    def decode(self, structure):
        """The Controller a structure describes. Must accept any structure apply() can produce."""

    @abstractmethod
    def encode(self, controller):
        """The structure describing a Controller of this representation (e.g. to start from a hand-written one)."""
