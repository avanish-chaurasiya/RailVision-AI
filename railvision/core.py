"""Dependency-free geometry, label filtering and advisory rules."""
from dataclasses import dataclass
from math import isfinite

Point = tuple[float, float]
Polygon = tuple[Point, ...]

# Illustrative image-plane trapezoid, NOT a surveyed 2.5-m railway corridor.
DEFAULT_ZONE: Polygon = ((0.45, 0.40), (0.55, 0.40), (0.93, 0.99), (0.07, 0.99))
CATEGORIES = {
    "person": "human",
    **dict.fromkeys(("animal", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"), "animal"),
    **dict.fromkeys(("vehicle", "road_vehicle", "bicycle", "motorcycle", "car", "bus", "truck", "train"), "vehicle"),
}
DEFAULT_CLASSES = frozenset(CATEGORIES)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self):
        x1, y1, x2, y2 = self.xyxy
        if (not self.label.strip() or not isfinite(self.confidence)
                or not 0 <= self.confidence <= 1
                or not all(isfinite(v) for v in self.xyxy)
                or x2 <= x1 or y2 <= y1):
            raise ValueError("Invalid detection")


@dataclass(frozen=True)
class Assessment:
    category: str
    in_zone: bool
    advisory: bool


def _cross(a: Point, b: Point, p: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    eps = 1e-9
    return (abs(_cross(a, b, p)) <= eps
            and min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps)


def _intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    if any((_on_segment(a, b, c), _on_segment(a, b, d),
            _on_segment(c, d, a), _on_segment(c, d, b))):
        return True
    return _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0


def parse_zone(value: str) -> Polygon:
    """Parse x,y;x,y;...; vertices must be normalized and ordered around the boundary."""
    try:
        polygon = tuple(tuple(float(v) for v in point.split(",")) for point in value.split(";"))
    except ValueError as exc:
        raise ValueError("Zone must be x,y;x,y;... using numbers in [0,1]") from exc
    if (len(polygon) < 3 or any(len(p) != 2 for p in polygon)
            or any(not isfinite(v) or not 0 <= v <= 1 for p in polygon for v in p)
            or len(set(polygon)) != len(polygon)):
        raise ValueError("Zone requires at least three distinct normalized x,y vertices")
    n = len(polygon)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _intersects(polygon[i], polygon[(i + 1) % n], polygon[j], polygon[(j + 1) % n]):
                raise ValueError("Zone boundary must not intersect itself")
    area2 = sum(polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0] * polygon[i][1] for i in range(n))
    if abs(area2) < 1e-9:
        raise ValueError("Zone must have nonzero area")
    return polygon


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray casting with boundary included."""
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if _on_segment(a, b, point):
            return True
        if (a[1] > y) != (b[1] > y):
            crossing_x = (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
            if x < crossing_x:
                inside = not inside
    return inside


def assess(detection: Detection, width: int, height: int, zone: Polygon,
           speed_kmh: float) -> Assessment:
    """Use bounding-box bottom center as a rough ground-contact proxy."""
    if width < 2 or height < 2 or not isfinite(speed_kmh) or speed_kmh < 0:
        raise ValueError("Invalid frame dimensions or simulated speed")
    x1, _, x2, y2 = detection.xyxy
    x = min(1.0, max(0.0, (x1 + x2) / (2 * (width - 1))))
    y = min(1.0, max(0.0, y2 / (height - 1)))
    in_zone = point_in_polygon((x, y), zone)
    category = CATEGORIES.get(detection.label.casefold(), "other")
    return Assessment(category, in_zone, in_zone and speed_kmh > 0)
