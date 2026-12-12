"""Plays a decoded controller (utility function, FSM, ...) by turning its high-level decisions into unit orders.

The controller only decides *what* to do (an Intent). This agent works out *how*: it gives every idle unit an order
through Java's AbstractionLayerAI (harvest, attack, train, build, idle), which handles pathfinding and orders that
last several steps, then converts the resulting unit actions into the env's action array.
"""
from abc import ABC, abstractmethod  
from dataclasses import dataclass 
from typing import Optional 

import numpy as np  

from agents.base import Agent
from microrts_java import encode_unit_action, game_state

# Features the controller sees each step, in this order. All are scaled to [0, 1]
FEATURES = (
    "bias",             # Always 1, so a controller can have a constant preference
    "resources",        # Our stored resources (10+ = 1)
    "own_workers",      # Our workers (10+ = 1)
    "own_army",         # Our light, heavy and ranged units (10+ = 1)
    "own_barracks",     # Our barracks, as a fraction of MAX_BARRACKS
    "enemy_workers",    # Enemy workers (10+ = 1)
    "enemy_army",       # Enemy light, heavy and ranged units (10+ = 1)
    "enemy_near_base",  # 1 = an enemy unit is next to one of our bases, 0 = enemies are a whole map away (or none)
    "time",             # Game time as a fraction of the agent's horizon
)
COMBAT_TYPES = ("Light", "Heavy", "Ranged")  # Units barracks can train
MAX_BARRACKS = 2  # Workers stop building barracks once we own this many
DEFEND_RADIUS = 4  # Defending units attack enemies within this Manhattan distance of our nearest base
COUNT_SCALE = 10  # Unit and resource counts are divided by this (and capped at 1) to make features


@dataclass
class Intent:
    """What the controller wants this step. ControllerAgent turns it into orders for every unit that needs one."""
    train_worker: bool = False  # Bases train workers when there are enough resources
    build_barracks: bool = False  # One worker builds a barracks (while we own fewer than MAX_BARRACKS)
    barracks_unit: Optional[str] = None  # "Light", "Heavy" or "Ranged" for barracks to train; None = train nothing
    worker_task: str = "harvest"  # What workers that aren't building do: "harvest" or "attack"
    army_task: str = "attack"  # What combat units do: "attack" (nearest enemy) or "defend" (stay home, fight intruders)


class Controller(ABC):
    """A play-style: maps the feature vector to an Intent each step. Representations in pcgrl/ decode controller
    structures into these."""

    def reset(self):
        """Called at the start of every game. Override to clear state kept between steps (e.g. an FSM's state)."""
        pass

    @abstractmethod
    def decide(self, features):
        """Input: float array of shape (len(FEATURES),), in FEATURES order. Output: an Intent."""
        pass


class _GameView:
    """The current game state from one player's point of view, sorted into the lists the agent needs."""

    def __init__(self, gs, player):
        self.gs = gs
        self.pgs = gs.getPhysicalGameState()  # The map: size and units
        self.player = gs.getPlayer(player)  # Java Player object (needed by buildIfNotAlreadyBuilding)
        self.resources = self.player.getResources()  # Resources we have stored
        units = list(self.pgs.getUnits())
        self.mine = [u for u in units if u.getPlayer() == player]
        self.enemies = [u for u in units if u.getPlayer() not in (player, -1)]  # -1 = nobody's (resources)
        self.resource_units = [u for u in units if u.getType().isResource]
        self.bases = self.of_type(self.mine, "Base")
        self.barracks = self.of_type(self.mine, "Barracks")

    @staticmethod
    def of_type(units, *names):
        """The units whose type is one of names."""
        return [u for u in units if str(u.getType().name) in names]


def distance(a, b):
    """Manhattan distance between two units."""
    return abs(a.getX() - b.getX()) + abs(a.getY() - b.getY())


def closest(unit, others):
    """The unit in others nearest to unit, or None if others is empty."""
    return min(others, key=lambda o: distance(unit, o), default=None)


class ControllerAgent(Agent):
    """
    Plays a Controller. Game._init_agents() calls bind() with the game client before the game starts.
    """
    
    def __init__(self, controller, horizon=2000):
        self.controller = controller  # Decides the Intent each step
        self.horizon = horizon  # Game length the "time" feature is measured against (usually the game's max_steps)

    def bind(self, client, utt, player):
        """
        Attach to a new game: the Java game client, its unit type table, and which player this agent controls.
        """
        # Imported here because Java classes are only importable once the env has started the JVM
        from ai.abstraction import Build, WorkerRush
        
        self.client = client  # Java game client, to read the current game state from
        self.player = player  # Which player this agent controls
        self.radius = client.maxAttackRadius // 2  # Attack square half-width (client stores the width, 7)
        
        # Any concrete AbstractionLayerAI works as an order book: we only use its order methods and translateActions,
        # never its own getAction. A fresh one per game, because it remembers orders for the previous game's units
        self.orders = WorkerRush(utt)
        
        self.build_order = Build  # Java class of a "build" order, to spot workers that are already building
        self.types = {name: utt.getUnitType(name) for name in ("Worker", "Barracks") + COMBAT_TYPES}
        self.controller.reset()

    def features(self, view):
        """The controller's input for this step: float array in FEATURES order, each value in [0, 1]."""
        def count(units):
            return min(len(units) / COUNT_SCALE, 1.0)
        size = view.pgs.getWidth() + view.pgs.getHeight()  # Longest Manhattan distance on the map
        nearest = min((distance(e, b) for e in view.enemies for b in view.bases), default=size)
        return np.array([
            1.0,
            min(view.resources / COUNT_SCALE, 1.0),
            count(view.of_type(view.mine, "Worker")),
            count(view.of_type(view.mine, *COMBAT_TYPES)),
            min(len(view.barracks), MAX_BARRACKS) / MAX_BARRACKS,
            count(view.of_type(view.enemies, "Worker")),
            count(view.of_type(view.enemies, *COMBAT_TYPES)),
            1.0 - min(nearest, size) / size,
            min(view.gs.getTime() / self.horizon, 1.0),
        ])

    def act(self, obs, mask):
        """See Agent.act. obs is unused: the agent reads the game state directly."""
        gs = game_state(self.client)
        view = _GameView(gs, self.player)
        intent = self.controller.decide(self.features(view))
        self.give_orders(view, intent)
        # Turn every unit's order into this step's unit action (pathfinding happens here)
        player_action = self.orders.translateActions(self.player, gs)
        width = view.pgs.getWidth()
        action = np.zeros((mask.shape[0], 7), dtype=np.int32)  # Default every cell to NOOP
        for pair in player_action.getActions():  # (unit, UnitAction) pairs
            unit, ua = pair.m_a, pair.m_b
            cell = unit.getY() * width + unit.getX()
            unit_action = encode_unit_action(unit, ua, self.radius)
            if self.is_legal(mask[cell], unit_action):  # Anything the env wouldn't accept stays NOOP
                action[cell] = unit_action
        return action.reshape(-1)  # Flatten to (num_cells*7,)

    def give_orders(self, view, intent):
        """Give an order to each of our units that can take one, following the Intent."""
        budget = view.resources  # Resources not yet promised to anything this step
        workers = []  # Workers that still need an order
        for unit in view.mine:
            if view.gs.getActionAssignment(unit) is not None:  # Busy with a unit action: its order stays as it is
                continue
            name = str(unit.getType().name)
            if name == "Base":
                if intent.train_worker and budget >= self.types["Worker"].cost:
                    self.orders.train(unit, self.types["Worker"])
                    budget -= self.types["Worker"].cost
            elif name == "Barracks":
                unit_type = self.types.get(intent.barracks_unit)
                if unit_type is not None and budget >= unit_type.cost:
                    self.orders.train(unit, unit_type)
                    budget -= unit_type.cost
            elif name == "Worker":
                if not isinstance(self.orders.getAbstractAction(unit), self.build_order):  # Builders keep building
                    workers.append(unit)
            elif unit.getType().canAttack:
                self.army_order(view, unit, intent.army_task)
        budget = self.build_barracks(view, intent, workers, budget)
        for worker in workers:
            self.worker_order(view, worker, intent.worker_task)

    def build_barracks(self, view, intent, workers, budget):
        """If the Intent asks for a barracks and one can be afforded, take a worker off workers to build it."""
        barracks = self.types["Barracks"]
        building = any(isinstance(self.orders.getAbstractAction(u), self.build_order) for u in view.mine)
        if (intent.build_barracks and workers and not building and len(view.barracks) < MAX_BARRACKS
                and budget >= barracks.cost):
            from java.util import ArrayList  # Java list of map cells already reserved for other buildings
            builder = workers.pop(0)
            # Builds next to the worker, at the nearest free cell Java finds
            self.orders.buildIfNotAlreadyBuilding(builder, barracks, builder.getX(), builder.getY(), ArrayList(),
                                                  view.player, view.pgs)
            budget -= barracks.cost
        return budget

    def worker_order(self, view, worker, task):
        """Harvest from the nearest resource (falling back to attacking if impossible), or attack the nearest enemy."""
        if task == "harvest":
            resource, base = closest(worker, view.resource_units), closest(worker, view.bases)
            if resource is not None and base is not None:
                self.orders.harvest(worker, resource, base)
                return
        self.attack_nearest(view, worker)

    def army_order(self, view, unit, task):
        """Attack the nearest enemy, or defend: attack enemies near our nearest base and otherwise stay put."""
        if task == "defend":
            base = closest(unit, view.bases)
            if base is not None:
                intruders = [e for e in view.enemies if distance(e, base) <= DEFEND_RADIUS]
                target = closest(unit, intruders)
                if target is not None:
                    self.orders.attack(unit, target)
                else:
                    self.orders.idle(unit)  # Idle units still fight back against enemies in range
                return
        self.attack_nearest(view, unit)

    def attack_nearest(self, view, unit):
        """Attack the nearest enemy unit, or idle if there are none."""
        target = closest(unit, view.enemies)
        if target is not None:
            self.orders.attack(unit, target)
        else:
            self.orders.idle(unit)

    def is_legal(self, cell_mask, unit_action):
        """True if every component of the 7-part unit_action that its action type uses is allowed by cell_mask."""
        parts = self.split_mask(cell_mask)
        action_type = unit_action[0]
        used = {1: [1], 2: [2], 3: [3], 4: [4, 5], 5: [6]}.get(action_type, [])  # Components each type reads
        return bool(parts[0][action_type]) and all(parts[k][unit_action[k]] for k in used)
