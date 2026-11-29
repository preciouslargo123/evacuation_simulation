from .base import BaseHazard


class DrillHazard(BaseHazard):
    """
    Evacuation drill: the alarm sounds but there is no fire or smoke.

    Used as the baseline scenario, so that the effect of a hazard on
    evacuation time and congestion can be measured against a run with
    identical occupants and no hazard.
    """

    name = "Drill"

    def __init__(self, environment, **_ignored):
        super().__init__(environment)
        self.fire = set()
        self.burnt = set()
        self.smoke = {}
        self.event = "EVACUATION DRILL - NO FIRE"

    def reset(self):
        super().reset()
        self.fire = set()
        self.burnt = set()
        self.smoke = {}

    def heat_at(self, cell):
        return 0

    def smoke_at(self, cell):
        return 0.0

    def cost_at(self, cell):
        return 0.0