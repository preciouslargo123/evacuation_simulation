from .base import BaseHazard
class DrillHazard(BaseHazard):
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