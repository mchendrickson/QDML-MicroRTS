"""Records what both players saw and did in a game by reading the Java game state, so Java bots can be measured too."""
import numpy as np  # Array maths for building the recorded arrays
from PIL import Image
from jpype.types import JArray, JInt  # Java int arrays, to receive legal-action masks from Java

from diversity.metric import Trajectory  # Container for one player's recorded game
from microrts_java import encode_unit_action, game_state  # Read the game state and convert Java actions

NUM_PLANES = [5, 5, 3, 8,
              6]  # One-hot sizes of the 5 observation features: hp, resources, owner, unit type, unit action
MASK_SIZE = 78  # Legal-action mask length per cell (6+4+4+4+4+7+49)


def encode_obs(raw):
    """Turn Java's (5, H, W) observation (one integer per feature) into (H, W, 27) one-hot planes, like the env does."""
    raw = np.asarray(raw).reshape(len(NUM_PLANES), -1)  # (5, H*W)
    raw = raw.clip(0, np.array([NUM_PLANES]).T - 1)  # Cap each feature at its last plane (e.g. hp 4+ -> plane 4)
    offsets = np.cumsum([0] + NUM_PLANES[:-1])  # First plane index of each feature: [0, 5, 10, 13, 21]
    planes = np.zeros((raw.shape[1], sum(NUM_PLANES)), dtype=np.uint8)  # (H*W, 27)
    cells = np.arange(raw.shape[1])  # Cell index for every column of raw
    for f in range(len(NUM_PLANES)):  # Set the one-hot plane for each feature of each cell
        planes[cells, raw[f] + offsets[f]] = 1
    return planes


class GameRecorder:
    """Pass to play(recorder=...). Records each player's observation, legal-action mask and started actions.

    Everything is read from the Java game state, so it works the same for Python agents and Java bots.
    """

    def __init__(self):
        self.steps = {p: {"obs": [], "mask": [], "resources": [], "action": []} for p in
                      (0, 1)}  # Per player, one entry per step
        self.start_time = None  # Game time when the current step began

    def before_step(self, client):
        """Called by play() just before each step: record what each player sees and may do."""
        gs = game_state(client)
        pgs = gs.getPhysicalGameState()  # The map: size and units
        self.width, self.height = pgs.getWidth(), pgs.getHeight()
        self.start_time = gs.getTime()  # Actions that start this step are stamped with this time
        for p in (0, 1):
            self.steps[p]["obs"].append(encode_obs(gs.getMatrixObservation(p)).reshape(self.height, self.width, -1))
            self.steps[p]["mask"].append(self._mask(client, gs, p))
            self.steps[p]["resources"].append(gs.getPlayer(p).getResources())  # Resources

    def after_step(self, client):
        """Called by play() just after each step: record the actions each player's units started this step."""
        gs = game_state(client)
        actions = {p: np.zeros((self.width * self.height, 7), dtype=np.int8) for p in (0, 1)}  # Default 0 = NOOP
        radius = client.maxAttackRadius // 2  # Attack targets are a (2*radius+1)^2 square centred on the unit
        for assignment in gs.getUnitActions().values():  # Every unit that is currently carrying out an action
            if assignment.time != self.start_time:  # Started on an earlier step: already recorded then
                continue
            unit, ua = assignment.unit, assignment.action  # The unit and the action it started
            cell = unit.getY() * self.width + unit.getX()  # Units only change cell when a move finishes
            actions[unit.getPlayer()][cell] = encode_unit_action(unit, ua, radius)
        for p in (0, 1):
            self.steps[p]["action"].append(actions[p])

    def trajectories(self, winner):
        """The recorded game as (player 0's Trajectory, player 1's Trajectory)."""
        trajectories = []
        for p in (0, 1):
            fields = {}
            for key, per_step in self.steps[p].items():
                fields[key] = np.stack(per_step)  # List of T per-step arrays -> one array with a leading time axis
            trajectories.append(Trajectory(**fields, player=p, winner=winner))
        return tuple(trajectories)

    def _mask(self, client, gs, player):
        """(H*W, 78) bool legal-action mask for one player, computed the same way the env computes it."""
        from rts import UnitAction  # Java class; importable once the env has started the JVM
        mask = np.zeros((self.width * self.height, MASK_SIZE), dtype=bool)
        utt = gs.getUnitTypeTable()  # Unit stats (costs, ranges) the legality checks need
        for unit in gs.getUnits():
            # Only units of this player that aren't already busy can be given an action
            if unit.getPlayer() == player and gs.getActionAssignment(unit) is None:
                cell_mask = JArray(JInt)(MASK_SIZE)  # Java fills this in with 1s for the legal options
                UnitAction.getValidActionArray(unit, gs, utt, cell_mask, client.maxAttackRadius, 0)
                mask[unit.getY() * self.width + unit.getX()] = np.array(cell_mask, dtype=bool)
        return mask


class FrameRecorder:
    """Pass to play(recorder=...) to keep a frame of the board after every step, then save() them as a GIF.

    Frames are drawn by a game panel of the recorder's own that is never shown, rather than by client.render(True).
    That method paints the game window from this thread while Swing may be repainting the same window, and both share
    one back buffer, so some frames came out blank or half drawn and the GIF flickered.
    """
    SIZE = 640  # Frames are drawn at this width and height, like the game window
    END_HOLD_MS = 2000  # How long the GIF shows the last frame before it loops back to the start

    def __init__(self):
        self.frames = []
        self.panel = None  # The game panel frames are drawn with, made on the first frame (the JVM is running by then)
        self.time = -1  # Game time of the last frame kept

    def _grab(self, client):
        gs = game_state(client)
        if gs.getTime() < self.time:  # The env resets itself in the step that ends a game: don't keep the new board
            return
        self.time = gs.getTime()
        if self.panel is None:
            from gui import PhysicalGameStatePanel  # Java classes; importable once the env has started the JVM
            from java.awt.image import BufferedImage
            self.panel = PhysicalGameStatePanel(gs, None, client.renderTheme)  # Same colours as render()
            self.panel.setSize(self.SIZE, self.SIZE)
            self.image = BufferedImage(self.SIZE, self.SIZE, BufferedImage.TYPE_3BYTE_BGR)
        self.panel.setStateCloning(gs)  # Draw a copy, so the game can't change under the drawing
        graphics = self.image.createGraphics()
        # Java's print() (print_ in Python, where print is a keyword) draws straight into the image, without Swing's
        # shared back buffer
        self.panel.print_(graphics)
        graphics.dispose()
        raw = np.array(self.image.getRaster().getDataBuffer().getData())  # 640x640 BGR bytes
        b, g, r = Image.frombytes("RGB", (self.SIZE, self.SIZE), raw).split()
        self.frames.append(Image.merge("RGB", (r, g, b)).quantize())  # Palette images take a third of the memory

    def before_step(self, client):
        if not self.frames:  # Also keep the board before the first move
            self._grab(client)

    def after_step(self, client):
        self._grab(client)

    def save(self, path, fps):
        durations = [round(1000 / fps)] * (len(self.frames) - 1) + [self.END_HOLD_MS]  # Hold the final board
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=durations, loop=0)
