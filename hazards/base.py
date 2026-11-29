class BaseHazard:
    name = "Base"

    def __init__(self, environment):
        self.env = environment
        self.elapsed = 0.0
        self.intensity = 1.0

    def reset(self):
        self.elapsed = 0.0

    def update(self, dt):
        self.elapsed += dt

    def cost_at(self, cell):
        return 0.0

    def is_dangerous(self, cell):
        return self.cost_at(cell) >= 5.0
