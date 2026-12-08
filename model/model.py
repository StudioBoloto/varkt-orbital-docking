"""Автономная модель орбитальной встречи и стыковки в KSP."""

import argparse
import csv
import json
from dataclasses import dataclass
from math import cos, exp, hypot, radians, sin, sqrt
from pathlib import Path

from orbital import (
    ZERO, Vec, add, approach_velocity, clamp, dot, norm, period, plan_transfer,
    route_around_target, scale, standoff_state, sub,
)

MU = 3.5316e12
KERBIN_RADIUS = 600_000.0
STANDOFF = 220.0
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TELEMETRY_PATH = PROJECT_ROOT / "data" / "telemetry" / "ksp-flight-test-telemetry.csv"
RESULT_PATH = PROJECT_ROOT / "data" / "telemetry" / "ksp-flight-test-result.json"

# Параметры автономной модели, отсутствующие в журнале управляющих команд.
RCS_ACCELERATION = 0.25
ATTITUDE_TIME_CONSTANT = 1.0
CAPTURE_RADIUS = 0.50
CAPTURE_SPEED = 0.25


@dataclass(frozen=True)
class Orbit:
    periapsis_altitude: float
    apoapsis_altitude: float
    mean_anomaly_at_epoch: float = 0.0

    @property
    def semimajor_axis(self) -> float:
        return KERBIN_RADIUS + (self.periapsis_altitude + self.apoapsis_altitude) / 2

    @property
    def period(self) -> float:
        return period(MU, self.semimajor_axis)

    def state(self, t: float) -> tuple[Vec, Vec]:
        a = self.semimajor_axis
        e = (self.apoapsis_altitude - self.periapsis_altitude) / (2 * a)
        mean_motion = sqrt(MU / a**3)
        mean_anomaly = self.mean_anomaly_at_epoch + mean_motion * t
        eccentric_anomaly = mean_anomaly
        for _ in range(5):
            eccentric_anomaly -= (
                eccentric_anomaly - e * sin(eccentric_anomaly) - mean_anomaly
            ) / (1 - e * cos(eccentric_anomaly))
        c, s = cos(eccentric_anomaly), sin(eccentric_anomaly)
        b = a * sqrt(1 - e**2)
        rate = mean_motion / (1 - e * c)
        return (a * (c - e), b * s, 0.0), (-a * s * rate, b * c * rate, 0.0)


def gravity(position: Vec) -> Vec:
    return scale(position, -MU / norm(position)**3)


def propagate(position: Vec, velocity: Vec, duration: float) -> tuple[Vec, Vec]:
    """Интегрирование движения в поле Кербина методом Рунге–Кутты."""
    steps = max(1, int(duration / 2) + 1)
    dt = duration / steps
    for _ in range(steps):
        a1 = gravity(position)
        v2 = add(velocity, scale(a1, dt / 2))
        a2 = gravity(add(position, scale(velocity, dt / 2)))
        v3 = add(velocity, scale(a2, dt / 2))
        a3 = gravity(add(position, scale(v2, dt / 2)))
        v4 = add(velocity, scale(a3, dt))
        a4 = gravity(add(position, scale(v3, dt)))
        position = add(position, scale(add(add(velocity, v4), scale(add(v2, v3), 2)), dt / 6))
        velocity = add(velocity, scale(add(add(a1, a4), scale(add(a2, a3), 2)), dt / 6))
    return position, velocity


def rendezvous(target: Orbit, chaser: Orbit) -> tuple[float, float, float, float, float]:
    transfer = plan_transfer(
        MU, chaser.state, target.state, chaser.period, target.period,
        0.0, KERBIN_RADIUS + 70_000, standoff=STANDOFF,
    )
    position, velocity = chaser.state(transfer.depart_ut)
    duration = transfer.arrive_ut - transfer.depart_ut
    position, velocity = propagate(position, add(velocity, transfer.departure_dv), duration)
    aim, aim_velocity = standoff_state(*target.state(transfer.arrive_ut), STANDOFF)
    velocity = add(velocity, transfer.arrival_dv)
    return (
        transfer.depart_ut, duration, transfer.cost,
        norm(sub(position, aim)), norm(sub(velocity, aim_velocity)),
    )


@dataclass(frozen=True)
class DockSample:
    t: float
    range_m: float
    speed: float
    axial: float
    lateral: float
    angle: float


def read_dock_telemetry() -> list[DockSample]:
    with TELEMETRY_PATH.open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == "dock"]
    epoch = float(rows[0]["ut_s"])
    return [
        DockSample(
            float(row["ut_s"]) - epoch, float(row["range_m"]),
            float(row["relative_speed_m_s"]), float(row["axial_gap_m"]),
            float(row["lateral_error_m"]), float(row["attitude_error_deg"]),
        )
        for row in rows
    ]


def simulate_dock(initial: DockSample) -> tuple[list[DockSample], str]:
    dt = 0.1
    position = (initial.lateral, initial.axial, 0.0)
    # Журнал содержит только модуль скорости. Задаём её вдоль линии визирования.
    velocity = scale(position, -initial.speed / norm(position))
    estimated_velocity = ZERO
    previous_position = position
    angle_error = initial.angle
    route = route_around_target(position) + [(0, 24, 0), (0, 8, 0), (0, 3, 0)]
    braking = 0.45 * RCS_ACCELERATION
    acceleration_cap = 0.85 * RCS_ACCELERATION
    waypoint = consecutive = 0
    history = []

    for step in range(round(780 / dt) + 1):
        x, axial, z = position
        distance, speed = norm(position), norm(velocity)
        lateral = hypot(x, z)
        history.append(DockSample(step * dt, distance, speed, axial, lateral, angle_error))
        if distance < 1 and (axial < -0.10 or lateral > 0.20):
            return history, "выход из коридора стыковки"
        if (
            distance <= CAPTURE_RADIUS and axial >= 0 and lateral <= 0.20
            and angle_error < 4 and speed <= CAPTURE_SPEED and dot(position, velocity) < 0
        ):
            return history, "условия захвата выполнены"

        measured_velocity = scale(sub(position, previous_position), 1 / dt)
        estimated_velocity = add(scale(estimated_velocity, 0.35), scale(measured_velocity, 0.65))
        previous_position = position
        if waypoint < len(route):
            desired = route[waypoint]
            park = waypoint == len(route) - 1
            close = waypoint >= len(route) - 2
            position_tolerance, speed_tolerance = (
                (0.13, 0.11) if park else (0.55, 0.28) if close else (2.3, 0.8)
            )
            good = (
                norm(sub(desired, position)) < position_tolerance
                and norm(estimated_velocity) < speed_tolerance and (not park or angle_error < 3)
            )
            consecutive = consecutive + 1 if good else 0
            if consecutive >= (5 if park else 2):
                waypoint += 1
                consecutive = 0
            maximum_speed = min(3.0, max(0.23, distance * 0.039))
        else:
            aligned = lateral < (0.10 if axial > 1.5 else 0.14) and angle_error < 4
            desired = (0, -0.04, 0) if aligned else (0, 3, 0)
            maximum_speed = 0.18 if aligned else 0.22

        desired_speed = approach_velocity(sub(desired, position), maximum_speed, braking)
        command = scale(sub(desired_speed, estimated_velocity), 1 / 1.25)
        acceleration = tuple(clamp(component, -acceleration_cap, acceleration_cap) for component in command)
        position = add(position, add(scale(velocity, dt), scale(acceleration, dt**2 / 2)))
        velocity = add(velocity, scale(acceleration, dt))
        angle_error *= exp(-dt / ATTITUDE_TIME_CONSTANT)

    return history, "истекло время сближения"


def export_csv(path: Path, model: list[DockSample], telemetry: list[DockSample]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["source", "elapsed_s", "range_m", "relative_speed_m_s",
                         "axial_gap_m", "lateral_error_m", "attitude_error_deg"])
        for source, samples in (("model", model), ("ksp", telemetry)):
            for sample in samples:
                writer.writerow([source, f"{sample.t:.3f}", f"{sample.range_m:.6f}",
                                 f"{sample.speed:.6f}", f"{sample.axial:.6f}",
                                 f"{sample.lateral:.6f}", f"{sample.angle:.6f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Сохранить расчёт и телеметрию в CSV")
    args = parser.parse_args()

    target = Orbit(99_700, 100_040, radians(30))
    chaser = Orbit(79_700, 79_710)
    depart, duration, delta_v, miss, velocity_error = rendezvous(target, chaser)
    print(f"Периоды орбит Маяка-100 и Вектора-80: {target.period:.2f} и {chaser.period:.2f} с")
    print(f"Переход при начальной фазе 30°: ожидание {depart:.1f} с, перелёт {duration:.1f} с, "
          f"суммарная Δv {delta_v:.2f} м/с")
    print(f"Численная ошибка прибытия к точке в 220 м от цели: {miss:.6f} м, "
          f"ошибка скорости после торможения: {velocity_error:.8f} м/с")

    telemetry = read_dock_telemetry()
    history, status = simulate_dock(telemetry[0])
    last, reference = history[-1], telemetry[-1]
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    print(f"Модель: {status} при t = {last.t:.1f} с, зазор {last.range_m:.3f} м, "
          f"скорость {last.speed:.3f} м/с")
    print(f"KSP: {len(telemetry)} отсчётов, последний при t = {reference.t:.3f} с, "
          f"зазор {reference.range_m:.3f} м, скорость {reference.speed:.3f} м/с")
    if result["docked"]:
        print(f"KSP подтвердил соединение при UT {result['dock_ut_s']:.3f} с")

    if args.csv:
        export_csv(args.csv, history, telemetry)


if __name__ == "__main__":
    main()
