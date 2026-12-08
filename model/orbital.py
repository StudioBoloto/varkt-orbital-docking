"""Orbital calculations in SI units, independent of KSP and kRPC."""

from dataclasses import dataclass
from math import acos, atan2, cos, cosh, pi, sin, sinh, sqrt, tau

Vec = tuple[float, float, float]
ZERO: Vec = (0.0, 0.0, 0.0)


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vec, k: float) -> Vec:
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a: Vec) -> float:
    return sqrt(dot(a, a))


def unit(a: Vec) -> Vec:
    length = norm(a)
    if length < 1e-10:
        raise ValueError("Cannot normalize a zero vector")
    return scale(a, 1 / length)


def clamp(value, lower, upper):
    return min(max(value, lower), upper)


def limit(a: Vec, maximum: float) -> Vec:
    length = norm(a)
    return scale(a, maximum / length) if length > maximum else a


def angle(a: Vec, b: Vec) -> float:
    return acos(clamp(dot(unit(a), unit(b)), -1.0, 1.0))


def period(mu, radius):
    return tau * sqrt(radius**3 / mu)


def apsis_speed(mu, radius, opposite_radius):
    return sqrt(mu * (2 / radius - 2 / (radius + opposite_radius)))


def periapsis_radius(mu, position, velocity):
    momentum = cross(position, velocity)
    eccentricity = norm(sub(scale(cross(velocity, momentum), 1 / mu), unit(position)))
    return dot(momentum, momentum) / (mu * (1 + eccentricity))


def _stumpff(z):
    if abs(z) < 1e-5:
        return 0.5 - z / 24 + z*z / 720, 1/6 - z / 120 + z*z / 5040
    r = sqrt(abs(z))
    if z > 0:
        return (1 - cos(r)) / z, (r - sin(r)) / r**3
    return (cosh(r) - 1) / (-z), (sinh(r) - r) / r**3


def lambert(mu, start: Vec, end: Vec, seconds: float) -> tuple[Vec, Vec]:
    """Zero-revolution Lambert solution along the short arc between two positions."""
    r1, r2 = norm(start), norm(end)
    cos_arc = clamp(dot(start, end) / (r1 * r2), -1.0, 1.0)
    if seconds <= 0 or abs(cos_arc) > 1 - 1e-11:
        raise ValueError("Degenerate Lambert geometry")
    a = sqrt(r1 * r2 * (1 + cos_arc))

    def time_and_y(z):
        c, s = _stumpff(z)
        y = r1 + r2 + a * (z * s - 1) / sqrt(c)
        if y <= 0:
            return 0.0, y
        x = sqrt(y / c)
        return (x**3 * s + a * sqrt(y)) / sqrt(mu), y

    lo, hi = -1.0, (2 * pi - 0.01)**2
    while time_and_y(lo)[0] > seconds and lo > -128:
        lo *= 2
    if not time_and_y(lo)[0] <= seconds <= time_and_y(hi)[0]:
        raise ValueError("Lambert time of flight is out of bounds")
    for _ in range(64):
        z = (lo + hi) / 2
        if time_and_y(z)[0] < seconds:
            lo = z
        else:
            hi = z
    _, y = time_and_y((lo + hi) / 2)
    f, g, g_dot = 1 - y / r1, a * sqrt(y / mu), 1 - y / r2
    return scale(sub(end, scale(start, f)), 1 / g), scale(sub(scale(end, g_dot), start), 1 / g)


def standoff_state(position, velocity, standoff):
    # Stay radially above the target. Include the rotation of the offset.
    r = norm(position)
    radial = unit(position)
    tangential = sub(velocity, scale(radial, dot(velocity, radial)))
    return add(position, scale(radial, standoff)), add(velocity, scale(tangential, standoff / r))


@dataclass(frozen=True)
class Transfer:
    depart_ut: float
    arrive_ut: float
    departure_dv: Vec
    arrival_dv: Vec

    @property
    def cost(self):
        return norm(self.departure_dv) + norm(self.arrival_dv)


def plan_transfer(mu, own_state, target_state, own_period, target_period,
                  earliest_ut, minimum_radius, standoff=220.0):
    """Find a phasing window and aim for a point offset from the target."""
    r1, v1 = own_state(earliest_ut)
    r2, _ = target_state(earliest_ut)
    radial = unit(r1)
    tangent = unit(sub(v1, scale(radial, dot(v1, radial))))
    phase = atan2(dot(r2, tangent), dot(r2, radial))
    n1, n2 = tau / own_period, tau / target_period
    if n1 - n2 < 1e-5:
        raise ValueError("The chaser needs a lower, faster parking orbit")
    a = (norm(r1) + norm(r2) + standoff) / 2
    coast = 0.86 * period(mu, a) / 2
    lead = coast * (sqrt(mu / a**3) - n2)
    synodic = tau / (n1 - n2)
    center = earliest_ut + ((phase - lead) % tau) / (n1 - n2)
    if center - earliest_ut > synodic - 450:
        center -= synodic

    candidates = []
    for shift in (-360, -180, -80, 0, 80, 180, 360):
        depart = max(earliest_ut, center + shift)
        start, start_velocity = own_state(depart)
        for duration in (coast - 55, coast, coast + 55):
            arrive = depart + duration
            end, end_velocity = standoff_state(*target_state(arrive), standoff)
            arc = angle(start, end)
            if not 0.45 * pi < arc < 0.97 * pi:
                continue
            first, last = lambert(mu, start, end, duration)
            if dot(first, start_velocity) <= 0 or periapsis_radius(mu, start, first) < minimum_radius:
                continue
            candidates.append(Transfer(depart, arrive, sub(first, start_velocity), sub(end_velocity, last)))
    if not candidates or min(plan.cost for plan in candidates) > 145:
        raise ValueError("No low-cost transfer found from the current parking orbits")
    return min(candidates, key=lambda plan: plan.cost)


def route_around_target(start: Vec, radius=65.0) -> list[Vec]:
    """Waypoints on the sphere leading to the front of the target port."""
    front = (0.0, 1.0, 0.0)
    direction = unit(start)
    arc = angle(direction, front)
    route = [scale(direction, radius)]
    if arc > 1e-5:
        transverse = sub(front, scale(direction, dot(direction, front)))
        sideways = unit(transverse) if norm(transverse) > 1e-5 else (1.0, 0.0, 0.0)
        pieces = max(1, int(arc / (pi / 8)) + 1)
        for i in range(1, pieces):
            theta = arc * i / pieces
            direction_i = add(scale(direction, cos(theta)), scale(sideways, sin(theta)))
            route.append(scale(direction_i, radius))
    route.append(scale(front, radius))
    return route


def approach_velocity(error: Vec, maximum_speed: float, brake_acceleration: float) -> Vec:
    distance = norm(error)
    if distance < 1e-7:
        return ZERO
    cap = min(maximum_speed, sqrt(2 * brake_acceleration * distance), distance / 2.8)
    return scale(error, cap / distance)
