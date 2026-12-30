import unittest
from railvision.core import DEFAULT_ZONE, Detection, assess, parse_zone, point_in_polygon
from railvision.__main__ import parse_classes


class GeometryTests(unittest.TestCase):
    def test_inside_outside_boundary(self):
        zone = parse_zone("0,0;1,0;1,1;0,1")
        self.assertTrue(point_in_polygon((.5, .5), zone))
        self.assertTrue(point_in_polygon((1, .5), zone))
        self.assertFalse(point_in_polygon((1.1, .5), zone))

    def test_reject_invalid_polygons(self):
        for value in ["0,0;0,0;1,1", "0,0;1,1;1,0;0,1", "0,0;.2,.2;1,1", "nan,0;1,0;0,1", "0,0;2,0;0,1"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_zone(value)

    def test_moving_in_zone(self):
        result = assess(Detection("person", .88, (40, 40, 60, 85)), 101, 101, DEFAULT_ZONE, 40)
        self.assertEqual(result.category, "human")
        self.assertTrue(result.in_zone)
        self.assertTrue(result.advisory)

    def test_zero_speed_suppresses_only_advisory(self):
        result = assess(Detection("cow", .9, (40, 40, 60, 85)), 101, 101, DEFAULT_ZONE, 0)
        self.assertEqual(result.category, "animal")
        self.assertTrue(result.in_zone)
        self.assertFalse(result.advisory)

    def test_outside_no_advisory(self):
        result = assess(Detection("truck", .6, (1, 10, 10, 30)), 101, 101, DEFAULT_ZONE, 50)
        self.assertEqual(result.category, "vehicle")
        self.assertFalse(result.in_zone)
        self.assertFalse(result.advisory)

    def test_custom_class_category(self):
        result = assess(Detection("debris", .9, (40, 40, 60, 85)), 101, 101, DEFAULT_ZONE, 40)
        self.assertEqual(result.category, "other")
        self.assertTrue(result.advisory)

    def test_custom_normalized_animal_category(self):
        self.assertEqual(assess(Detection("animal", .8, (40, 40, 60, 85)), 101, 101, DEFAULT_ZONE, 40).category, "animal")

    def test_invalid_detection_and_speed(self):
        with self.assertRaises(ValueError):
            Detection("person", 1.1, (0, 0, 1, 1))
        with self.assertRaises(ValueError):
            Detection("person", .5, (0, 0, 0, 1))
        with self.assertRaises(ValueError):
            assess(Detection("person", .5, (0, 0, 1, 1)), 10, 10, DEFAULT_ZONE, -1)

    def test_class_parser(self):
        self.assertIsNone(parse_classes("all"))
        self.assertEqual(parse_classes("person, Cow"), frozenset({"person", "cow"}))
