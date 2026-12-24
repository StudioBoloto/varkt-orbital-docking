"""Два запуска, встреча и стыковка в KSP 1. Все величины в СИ."""
import csv
import sys
from math import acos, atan2, cos, degrees, hypot, pi, sin, sqrt, tau
from time import monotonic, sleep, strftime
import krpc
import numpy as np
from numpy.linalg import norm

MAYAK, VEKTOR = "Mayak-100", "Vektor-80"
MU = 3.5316e12  # гравитационный параметр Кербина, м³/с²
RADIUS = 600_000

def unit(v):
    return np.array(v) / norm(v)

def angle(a, b):
    return degrees(acos(np.clip(np.dot(unit(a), unit(b)), -1, 1)))

def tick(deadline):
    if monotonic() > deadline:
        raise RuntimeError("Время ожидания истекло")
    sleep(0.1)

def stop(ship):
    c = ship.control
    c.throttle = c.right = c.forward = c.up = 0
    c.rcs = ship.auto_pilot.engaged = False

def coast(until, step=210):
    while until - sc.ut > 22:
        now = sc.ut
        sc.warp_to(min(now + step, until - 10), 100_000, 1)
        if sc.ut <= now + 1:
            break
    deadline = monotonic() + max(until - sc.ut, 0) + 35
    while sc.ut < until:
        tick(deadline)

def center():
    if not sc.can_save:
        raise RuntimeError("Переход в космический центр недоступен")
    rpc.game_scene = rpc.GameScene.space_center
    deadline = monotonic() + 75
    while rpc.game_scene != rpc.GameScene.space_center:
        tick(deadline)

def active(name):
    deadline = monotonic() + 90
    while rpc.game_scene != rpc.GameScene.flight:
        tick(deadline)
    while not sc.active_vessel or sc.active_vessel.name != name:
        tick(deadline)
    return sc.active_vessel

def ships():
    return {ship.name: ship for ship in sc.vessels}

def state(ship, ut, frame):
    orbit = ship.orbit
    return np.array(orbit.position_at(ut, frame)), np.array(orbit.velocity_at(ut, frame))

# Один и тот же манёвр нужен при выходе на орбиту, перелёте и торможении.
def burn(ship, ut, delta, tolerance=0.055):
    if norm(delta) <= tolerance:
        return
    frame = ship.orbit.body.non_rotating_reference_frame
    control, ap = ship.control, ship.auto_pilot
    duration = norm(delta) * ship.mass / ship.available_thrust
    start = ut - duration / 2
    coast(start - 22)
    if sc.ut > ut - 1:
        raise RuntimeError("Пропустили манёвр")
    node = control.add_node(ut, prograde=1)
    try:
        # Измеряем направления трёх осей манёвра в KSP.
        forward = unit(node.burn_vector(frame))
        node.prograde, node.normal = 0, 1
        normal = unit(node.burn_vector(frame))
        node.normal, node.radial = 0, 1
        radial = unit(node.burn_vector(frame))
        node.prograde = np.dot(delta, forward)
        node.normal = np.dot(delta, normal)
        node.radial = np.dot(delta, radial)
        if node.orbit.periapsis_altitude < 72000:
            raise RuntimeError("Перицентр ниже запаса в 72 км")
        ap.reference_frame = frame
        ap.target_direction = unit(node.remaining_burn_vector(frame))
        ap.engaged = True
        coast(start)
        deadline = monotonic() + 45 + 2.2 * duration
        while True:
            left = node.remaining_burn_vector(frame)
            if norm(left) <= tolerance:
                break
            ap.target_direction = unit(left)
            limit = 4 if norm(left) > 2 else 9
            acceleration = ship.available_thrust / ship.mass
            power = min(1, norm(left) / (0.85 * acceleration))
            control.throttle = power if angle(ship.direction(frame), left) < limit else 0
            tick(deadline)
    finally:
        stop(ship)
        node.remove()

def circularize(ship, height):
    frame = ship.orbit.body.non_rotating_reference_frame
    for attempt in range(3):
        orbit = ship.orbit
        high = abs(orbit.apoapsis_altitude - height)
        low = abs(orbit.periapsis_altitude - height)
        if max(high, low) <= 1000:
            return
        delay = orbit.time_to_apoapsis
        if attempt > 0 and high > low:
            delay = orbit.time_to_periapsis
        if delay < 15 and orbit.periapsis_altitude > 73_000:
            delay += orbit.period
        ut = sc.ut + max(15, delay)
        position, velocity = state(ship, ut, frame)
        up = unit(position)
        tangent = unit(velocity - up * np.dot(velocity, up))
        radius = norm(position)
        speed = sqrt(MU * (2 / radius - 2 / (radius + RADIUS + height)))
        burn(ship, ut, speed * tangent - velocity, 0.25)

def second_stage(ship, booster):
    ship.control.throttle = 0
    ship.control.activate_next_stage()
    deadline = monotonic() + 6
    while booster in ship.parts.engines:
        tick(deadline)
    ship.control.activate_next_stage()
    while ship.available_thrust < 1:
        tick(deadline)

def launch(name, height, crew, engine_name):
    print("Старт", name)
    sc.launch_vessel("VAB", name, "LaunchPad", crew=crew, recover=False)
    ship = active(name)
    control, ap = ship.control, ship.auto_pilot
    ship.parts.controlling = ship.parts.root
    engines = {e.part.name.replace("_", "."): e for e in ship.parts.engines}
    booster = engines[engine_name]
    control.sas = control.rcs = False
    ap.reference_frame = ship.surface_reference_frame
    ap.target_direction = (1, 0, 0)
    ap.engaged = True
    deadline = monotonic() + 12
    while ap.error >= 4:
        tick(deadline)
    control.throttle = 1
    control.activate_next_stage()
    while ship.thrust <= 0:
        tick(deadline)
    surface = ship.flight(ship.orbit.body.reference_frame)
    deadline = monotonic() + 390
    while ship.orbit.apoapsis_altitude < height + 4000:
        h = surface.mean_altitude
        if surface.vertical_speed < -25:
            raise RuntimeError("Ракета падает")
        if booster and not booster.has_fuel:
            second_stage(ship, booster)
            booster = None
        progress = np.clip((h - 650) / 39350, 0, 1)
        pitch = 90 - 90 * progress**0.6
        if surface.speed > 145 and h < 33000:
            path = degrees(atan2(surface.vertical_speed, max(surface.horizontal_speed, 1)))
            pitch = np.clip(pitch, max(0, path - 8), max(1, path + 8))
        ap.target_pitch_and_heading(pitch, 90)
        acceleration = max(1, ship.available_thrust / ship.mass)  # при смене ступеней тяга падает до нуля
        throttle = min(1, 25000 / max(surface.dynamic_pressure, 1), 30 / acceleration)
        if h > 28000:
            left = height + 4000 - ship.orbit.apoapsis_altitude
            throttle = min(throttle, max(0.085, left / 12000))
        control.throttle = throttle
        tick(deadline)
    stop(ship)
    if booster:
        second_stage(ship, booster)
    while surface.mean_altitude < 71000:
        tick(deadline)
    circularize(ship, height)
    orbit = ship.orbit
    print(name, orbit.periapsis_altitude, orbit.apoapsis_altitude, "м")
    if orbit.periapsis_altitude < height - 2500 or orbit.apoapsis_altitude > height + 2500:
        raise RuntimeError("Не вышли на заданную орбиту")
    return ship

# Ищем начальную скорость для перелёта по короткой дуге эллипса за заданное время.
def lambert(start, goal, seconds):
    r1, r2 = norm(start), norm(goal)
    a = sqrt(r1 * r2 + np.dot(start, goal))
    low, high = 0, tau
    for i in range(50):
        x = (low + high) / 2
        y = r1 + r2 - sqrt(2) * a * cos(x / 2)
        length = sqrt(y / (1 - cos(x)))
        time = (length**3 * (x - sin(x)) + a * sqrt(y)) / sqrt(MU)
        if time < seconds:
            low = x
        else:
            high = x
    if abs(time - seconds) > 0.01:
        raise RuntimeError("Нет подходящей траектории")
    return (goal - (1 - y / r1) * start) / (a * sqrt(y / MU))

def rendezvous(ship, target):
    frame = ship.orbit.body.non_rotating_reference_frame
    earliest = sc.ut + 125
    pos, vel = state(ship, earliest, frame)
    other, _ = state(target, earliest, frame)
    up = unit(pos)
    tangent = unit(vel - up * np.dot(vel, up))
    phase = atan2(np.dot(other, tangent), np.dot(other, up))
    rate = tau / target.orbit.period
    difference = tau / ship.orbit.period - rate
    radius = (norm(pos) + norm(other) + 220) / 2
    duration = 0.86 * pi * sqrt(radius**3 / MU)
    lead = duration * (sqrt(MU / radius**3) - rate)
    depart = earliest + ((phase - lead) % tau) / difference
    arrive = depart + duration
    print("До манёвра", round(depart - sc.ut), "с")
    if depart - sc.ut > 500:
        center()
        coast(depart - 95, 8000)
        sc.save(strftime("coast-%Y%m%d-%H%M%S"))
        sc.active_vessel = ships()[VEKTOR]
        ship, target = active(VEKTOR), ships()[MAYAK]
        if abs(sc.ut - (depart - 95)) > 65:
            raise RuntimeError("Сбилось время после смены сцены")
        frame = ship.orbit.body.non_rotating_reference_frame
    sc.target_vessel = target
    for ut in (depart, depart + 0.54 * duration, arrive - 70, arrive):
        coast(ut - 35)
        pos, vel = state(ship, ut, frame)
        other, speed = state(target, arrive, frame)
        up = unit(other)
        goal = other + 220 * up
        if ut < arrive:
            wanted = lambert(pos, goal, arrive - ut)
        else:
            if norm(goal - pos) > 350:
                raise RuntimeError("Большой промах")
            wanted = speed + 220 * (speed - up * np.dot(speed, up)) / norm(other)
        if norm(wanted - vel) > 100:
            raise RuntimeError("Слишком большой манёвр")
        burn(ship, ut, wanted - vel)
    distance = norm(ship.position(target.reference_frame))
    if not 75 < distance < 800 or norm(np.subtract(ship.velocity(frame), target.velocity(frame))) > 4:
        raise RuntimeError("Опасные условия для стыковки")
    return ship, target

def route(start):
    # На расстоянии 65 м обходим цель по дуге с шагом не более 22,5°.
    points = []
    azimuth = atan2(start[2], start[0])
    arc = acos(np.clip(start[1] / norm(start), -1, 1))
    for angle_left in np.arange(arc, 0, -pi / 8):
        r = 65 * sin(angle_left)
        points.append(np.array([r * cos(azimuth), 65 * cos(angle_left), r * sin(azimuth)]))
    for distance in (65, 24, 8, 3):
        points.append(np.array([0, distance, 0]))
    return points

def final_approach(position, error):
    x, y, z = position
    limit = 0.14 if y <= 1.5 else 0.10
    if hypot(x, z) < limit and error < 4:
        return np.array([0, -0.04, 0]), 0.18
    return np.array([0, 3, 0]), 0.22

def move(ship, frame, offset, velocity, limit):
    power = ship.available_rcs_acceleration
    braking = 0.45 * min(min(power.positive), min(np.abs(power.negative)))
    if braking < 0.008 or ship.resources.amount("MonoPropellant") < 1:
        raise RuntimeError("Недостаточно тяги RCS")
    distance = norm(offset)
    speed = min(limit, sqrt(2 * braking * distance), distance / 2.8)
    wanted = offset * speed / max(distance, 0.000001)
    acceleration = (wanted - velocity) / 1.25
    local = np.array(sc.transform_direction(acceleration, frame, ship.reference_frame))
    maximum = np.where(local >= 0, power.positive, np.abs(power.negative))
    x, y, z = np.clip(local / maximum, -0.85, 0.85)
    control = ship.control
    control.right, control.forward, control.up = x, y, -z

def dock(ship, target, log):
    port = ship.parts.docking_ports[0]
    goal = target.parts.docking_ports[0]
    frame = goal.reference_frame
    world = ship.orbit.body.non_rotating_reference_frame
    ship.parts.controlling = port.part
    sc.target_docking_port = goal
    ship.control.precision_mode = False
    ship.control.rcs = True
    ap = ship.auto_pilot
    ap.reference_frame = world
    ap.target_direction = -np.array(goal.direction(world))
    ap.engaged = True
    previous = np.array(port.position(frame))
    points = route(previous)
    velocity = np.zeros(3)
    last, count = sc.ut, 0
    deadline = monotonic() + 780
    while port.docked_part != goal.part:
        if port.state in (sc.DockingPortState.docking, sc.DockingPortState.docked):
            break
        now = sc.ut
        pos = np.array(port.position(frame))
        if now - last > 0.025:
            velocity = 0.35 * velocity + 0.65 * (pos - previous) / (now - last)
            last, previous = now, pos
        direction = -np.array(goal.direction(world))
        ap.target_direction = direction
        error = angle(port.direction(world), direction)
        if norm(pos) < 1 and (pos[1] < -0.1 or hypot(pos[0], pos[2]) > 0.2):
            raise RuntimeError("Опасное смещение портов")
        if points:
            aim = points[0]
            speed = np.clip(norm(pos) * 0.039, 0.23, 3)
            limits = {1: (0.13, 0.11, 5), 2: (0.55, 0.28, 2)}
            distance, slow, needed = limits.get(len(points), (2.3, 0.8, 2))
            aligned = len(points) > 1 or error < 3
            reached = norm(aim - pos) < distance and norm(velocity) < slow
            count = count + 1 if aligned and reached else 0
            if count == needed:
                points.pop(0)
                count = 0
        else:
            aim, speed = final_approach(pos, error)
        move(ship, frame, aim - pos, velocity, speed)
        log.writerow([now, "dock", norm(pos), norm(velocity), error])
        tick(deadline)
    stop(port.part.vessel)
    deadline = monotonic() + 18
    while port.docked_part != goal.part or port.part.vessel != goal.part.vessel:
        tick(deadline)
    return port.part.vessel

def verify(ship):
    for i in range(12):
        if ship.comms.can_communicate:
            break
        coast(sc.ut + ship.orbit.period / 12)
    print("Стыковка подтверждена. Связь", ship.comms.can_communicate)
    tanks = {p.name.replace("_", "."): p for p in ship.parts.all}
    donor, receiver = tanks["Rockomax16.BW"], tanks["fuelTankSmall"]
    for fuel, amount in [("LiquidFuel", 3.6), ("Oxidizer", 4.4)]:
        before = donor.resources.amount(fuel)
        old = receiver.resources.amount(fuel)
        transfer = sc.ResourceTransfer.start(donor, receiver, fuel, amount)
        deadline = monotonic() + 45
        while not transfer.complete:
            tick(deadline)
        sent = before - donor.resources.amount(fuel)
        received = receiver.resources.amount(fuel) - old
        if abs(sent - amount) > 0.05 or abs(received - amount) > 0.05:
            raise RuntimeError("Ошибка передачи " + fuel)
        print(f"{fuel} — передано {received:.2f} ед.")

def mission():
    if rpc.game_scene != rpc.GameScene.space_center or rpc.paused:
        raise RuntimeError("Откройте космический центр и снимите паузу")
    for name in (MAYAK, VEKTOR):
        if name not in sc.launchable_vessels("VAB") or name in ships():
            raise RuntimeError("Проверьте сборки и откройте чистую песочницу")
    pilots = [k.name for k in sc.kerbals if k.trait.lower() == "pilot"
              and k.roster_status == sc.RosterStatus.available and not k.inactive]
    if not pilots or sc.game_mode != sc.GameMode.sandbox:
        raise RuntimeError("Нужна песочница со свободным пилотом")
    if "--check" in sys.argv:
        print("Проверка пройдена")
        return
    target = launch(MAYAK, 100000, [], "liquidEngine2")
    for part in list(target.parts.antennas) + list(target.parts.solar_panels):
        if part.deployable and not part.deployed:
            part.deployed = True
    if target.comms.can_communicate:
        target.control.sas = True
        target.control.sas_mode = sc.SASMode.stability_assist
    center()
    ship = launch(VEKTOR, 80000, [pilots[0]], "liquidEngineMainsail.v2")
    ship, target = rendezvous(ship, ships()[MAYAK])
    print("Сближение завершено, начинаем стыковку")
    with open(strftime("dock-%Y%m%d-%H%M%S.csv"), "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["ut_s", "phase", "range_m", "relative_speed_m_s", "angle_deg"])
        joined = dock(ship, target, log)
    verify(joined)

if __name__ == "__main__":
    with krpc.connect(name="Kerbin", timeout=7, handshake_timeout=90, stall_timeout=120) as conn:
        sc, rpc = conn.space_center, conn.krpc
        started_in_center = rpc.game_scene == rpc.GameScene.space_center
        try:
            mission()
        finally:
            if started_in_center and rpc.game_scene == rpc.GameScene.flight and sc.active_vessel:
                stop(sc.active_vessel)
