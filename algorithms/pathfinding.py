
import heapq
import math


def normalize_cell(cell):
    """Ensure coordinates use (floor, x, y)."""
    if len(cell) == 2:
        return (0, int(cell[0]), int(cell[1]))

    return (int(cell[0]), int(cell[1]), int(cell[2]))


def astar(start, goals, environment, hazard_cost):
    """
    A* pathfinding for a multi-floor building.

    Coordinates use (floor, x, y).
    Returns a path excluding the starting cell.
    """

    start = normalize_cell(start)

    if not goals:
        return []

    goal_set = {
        normalize_cell(goal)
        for goal in goals
    }

    def heuristic(pos):

        floor, x, y = normalize_cell(pos)

        return min(
            abs(x - gx)
            + abs(y - gy)
            + abs(floor - gf) * 4
            for gf, gx, gy in goal_set
        )

    frontier = [
        (heuristic(start), 0.0, start)
    ]

    came_from = {}
    cost_so_far = {
        start: 0.0
    }

    while frontier:

        _, current_cost, current = heapq.heappop(frontier)

        if current in goal_set:

            path = []
            node = current

            while node != start:
                path.append(node)
                node = came_from[node]

            path.reverse()

            return path

        if current_cost > cost_so_far.get(current, math.inf):
            continue

        for raw_next in environment.neighbors(current):

            nxt = normalize_cell(raw_next)

            # Staircase movement has an additional travel cost.
            floor_change = abs(nxt[0] - current[0])

            step_cost = 1.0 + floor_change * 2.0

            # Add the cost of fire and smoke at the destination.
            step_cost += max(
                0.0,
                hazard_cost(nxt)
            )

            new_cost = current_cost + step_cost

            if new_cost < cost_so_far.get(nxt, math.inf):

                cost_so_far[nxt] = new_cost
                came_from[nxt] = current

                priority = new_cost + heuristic(nxt)

                heapq.heappush(
                    frontier,
                    (priority, new_cost, nxt)
                )

    return []
