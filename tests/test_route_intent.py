"""Offline checks for the deterministic router-style intent builder."""
import math
import re
import unittest

from src.data.route_paths import RoutePath
from src.models.route_intent import build_intent

INTENT_PATTERN = re.compile(r"^(follow the road|turn (left|right)|in \d+ m turn (left|right))$")


def path(points: list[tuple[float, float]]) -> RoutePath:
    """Build a valid path with arc length accumulated along the polyline."""
    arcs, total = [0.0], 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        total += math.hypot(x1 - x0, y1 - y0)
        arcs.append(total)
    n = len(points)
    return RoutePath(tuple((x, y, 0.0) for x, y in points), tuple(arcs),
                     tuple(1 for _ in range(n)), tuple(True for _ in range(n)))


class BuildIntentTests(unittest.TestCase):
    def test_straight_is_follow_the_road(self):
        self.assertEqual(build_intent(path([(0, 0), (50, 0), (100, 0)])), "follow the road")

    def test_left_turn_with_arc_distance(self):
        self.assertEqual(build_intent(path([(0, 0), (30, 0), (30, 20)])), "in 30 m turn left")

    def test_right_turn(self):
        self.assertEqual(build_intent(path([(0, 0), (25, 0), (25, -15)])), "in 25 m turn right")

    def test_shallow_turn_below_threshold(self):
        angled = (10 + 10 * math.cos(math.pi / 6), 10 * math.sin(math.pi / 6))
        self.assertEqual(build_intent(path([(0, 0), (10, 0), angled])), "follow the road")

    def test_turn_beyond_max_distance(self):
        self.assertEqual(build_intent(path([(0, 0), (400, 0), (400, 50)])), "follow the road")

    def test_distance_rounds_to_five(self):
        self.assertEqual(build_intent(path([(0, 0), (43, 0), (43, 10)])), "in 45 m turn left")

    def test_immediate_turn_drops_distance(self):
        self.assertEqual(build_intent(path([(0, 0), (2, 0), (2, 5)])), "turn left")

    def test_degenerate_and_short_paths(self):
        self.assertEqual(build_intent(path([(0, 0), (0, 0), (0, 0)])), "follow the road")
        self.assertEqual(build_intent(path([(0, 0)])), "follow the road")

    def test_output_never_leaks_flags_or_coordinates(self):
        for pts in ([(0, 0), (30, 0), (30, 20)], [(0, 0), (400, 0), (400, 50)],
                    [(0, 0), (2, 0), (2, 5)], [(0, 0), (50, 0), (100, 0)]):
            text = build_intent(path(pts))
            with self.subTest(text=text):
                self.assertRegex(text, INTENT_PATTERN)
                self.assertNotIn("on_route", text)


if __name__ == "__main__":
    unittest.main()
