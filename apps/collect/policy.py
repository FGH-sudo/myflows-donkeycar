"""Controllers and disturbances shared by the collectors.

The label of a frame is what the expert would do in the state the frame shows. The steering that is actually
applied may differ: ``Perturbation`` shifts it for a few frames at random times, so the car leaves its line and the
set also holds the views of drifting away and coming back, each still labelled with the expert's correction.
A set recorded from a perfect drive has no such views, and a model trained on it cannot recover from its own
small errors.
"""

from __future__ import annotations

import math


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def clip(value: float, low: float = -1., high: float = 1.) -> float:
    if not all(math.isfinite(float(v)) for v in (value, low, high)) or low > high:
        raise ValueError("control values and bounds must be finite and ordered")
    return max(low, min(high, float(value)))


def finite_float(value) -> float:
    result = finite(value)
    if result is None:
        raise ValueError("value must be finite")
    return result


class CteExpert:
    """Steer back to the lane centre from a signed lateral error (PD on the error and its filtered rate).

    ``sign`` is the direction of the correction: -1 when a positive steering makes the error grow, which is how
    DonkeySim reports its cross-track error.
    """

    def __init__(self, kp: float = .3, kd: float = .25, *, sign: float = -1., rate_smoothing: float = .5):
        if not all(math.isfinite(float(v)) for v in (kp, kd, sign, rate_smoothing)) \
                or kp <= 0 or kd < 0 or sign == 0 or not 0 < rate_smoothing <= 1:
            raise ValueError("kp must be positive, kd non-negative and rate_smoothing in (0, 1]")
        self.kp, self.kd, self.sign, self.alpha = float(kp), float(kd), float(sign), float(rate_smoothing)
        self.reset()

    def reset(self) -> None:
        self.previous = None
        self.rate = 0.

    def __call__(self, error: float, now: float) -> float:
        if not math.isfinite(error) or not math.isfinite(now):
            raise ValueError("error and clock must be finite")
        if self.previous is not None:
            last, at = self.previous
            dt = now - at
            if dt > 1e-3:
                self.rate += self.alpha * ((error - last) / dt - self.rate)
        self.previous = (float(error), float(now))
        return clip(self.sign * (self.kp * error + self.kd * self.rate))


class SpeedHold:
    """Throttle that holds a target speed (PI); for simulators that take a throttle but report a speed."""

    def __init__(self, target: float, *, kp: float = .15, ki: float = .05, limit: float = 1.):
        if not all(math.isfinite(float(v)) for v in (target, kp, ki, limit)) \
                or target <= 0 or kp < 0 or ki < 0 or not 0 < limit <= 1:
            raise ValueError("target speed and limits must be finite and positive, gains non-negative")
        self.target, self.kp, self.ki, self.limit = float(target), float(kp), float(ki), float(limit)
        self.reset()

    def reset(self) -> None:
        self.integral = 0.
        self.at = None

    def set_target(self, target: float, measured: float) -> None:
        if not math.isfinite(target) or target <= 0 or not math.isfinite(measured):
            raise ValueError("speed target must be finite and positive and measured speed must be finite")
        if target < self.target and measured > target:
            self.integral = min(0., self.integral)
        self.target = float(target)

    def __call__(self, speed: float, now: float) -> float:
        if not math.isfinite(speed) or not math.isfinite(now):
            raise ValueError("speed and clock must be finite")
        error = self.target - float(speed)
        if self.at is not None:
            # Bounded integral: a long standstill must not wind up into a launch.
            self.integral = clip(self.integral + error * max(0., min(.5, now - self.at)), -20., 20.)
        self.at = float(now)
        return clip(self.kp * error + self.ki * self.integral, -self.limit, self.limit)


class DrivingSpeedHold:
    """Track changing speed requests with a slew-limited setpoint and a damped, bounded pedal command."""

    controller = "preview_pi_v2"
    accel_mph_s = 2.6
    brake_mph_s = 3.2
    pedal_rise_s = .85
    pedal_fall_s = 1.3

    def __init__(self, target: float):
        if finite(target) is None or target <= 0:
            raise ValueError("initial speed target must be finite and positive")
        self.initial = float(target)
        self.reset()

    def reset(self) -> None:
        self.requested = self.target = self.initial
        self.at = self.previous_speed = None
        self.acceleration = self.trim = self.pedal = 0.

    def set_target(self, target: float, measured: float) -> None:
        if finite(target) is None or target <= 0 or finite(measured) is None:
            raise ValueError("speed target must be positive and speed telemetry must be finite")
        self.requested = float(target)

    def __call__(self, speed: float, now: float) -> float:
        if not math.isfinite(speed) or not math.isfinite(now):
            raise ValueError("speed and clock must be finite")
        if self.at is None:
            self.at, self.previous_speed = now, speed
            self.target = max(0., min(speed, self.requested))
            return self.pedal
        if now < self.at:
            raise ValueError("speed controller clock moved backwards")
        elapsed = now - self.at
        if elapsed == 0:
            return self.pedal
        dt = min(elapsed, .25)
        change = (self.requested - self.target) * -math.expm1(-dt / .32)
        self.target += clip(change, -self.brake_mph_s * dt, self.accel_mph_s * dt)
        acceleration = clip((speed - self.previous_speed) / elapsed, -25., 25.)
        self.acceleration += -math.expm1(-dt / .35) * (acceleration - self.acceleration)
        self.at, self.previous_speed = now, speed
        error = self.target - speed
        # Near steady speed the Lake car needs about .009 pedal per mph. The bounded trim
        # compensates for grade; it cannot build up through a prolonged acceleration or brake.
        proposed_trim = clip(self.trim + .032 * error * dt, -.16, .16)
        raw = .009 * self.target + .14 * error - .045 * self.acceleration + proposed_trim
        pedal = self.pedal + clip(clip(raw) - self.pedal, -self.pedal_fall_s * dt, self.pedal_rise_s * dt)
        if error * (raw - pedal) <= 0.:
            self.trim = proposed_trim
        self.pedal = pedal
        return pedal


class CornerSpeed:
    """Choose an expert target in mph from the visible bend and lateral displacement."""

    def __init__(self, minimum: float, maximum: float):
        if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum < maximum):
            raise ValueError("speed range requires 0 < minimum < maximum (mph)")
        self.minimum, self.maximum = float(minimum), float(maximum)
        self.reset()

    def reset(self) -> None:
        self.at = self.edge = None
        self.confidence = 0.
        self.geometry = self.minimum

    def target(self, view, *, width: int, steady: bool) -> float:
        """Instantaneous geometric pace for a reliable view; use update for sequential driving."""
        if not steady or not view.found:
            return self.minimum
        # Near/far line positions can differ on a straight when the car is parallel to a wall.
        # Use orientation farther ahead, fitted curvature and material lateral displacement.
        preview = view.far if view.preview is None else view.preview
        bend = max(abs(view.far), .9 * abs(preview), 1.5 * abs(view.curvature) / (width / 2.))
        weight = clip(max((bend - .045) / .32, (abs(view.lateral) - .14) / .51), 0., 1.)
        return self.maximum - (self.maximum - self.minimum) * weight

    def update(self, view, *, width: int, calibrated: bool, edge: int, now: float) -> float:
        """A new boundary can earn confidence even when its offset differs from the start line's."""
        if not math.isfinite(now) or self.at is not None and now < self.at:
            raise ValueError("speed planner needs a finite monotonic clock")
        elapsed = 0. if self.at is None else now - self.at
        if elapsed > .4 or self.edge is not None and edge != self.edge:
            self.confidence = min(self.confidence, .48)
        self.at, self.edge = now, edge
        dt = min(.25, elapsed)
        if not calibrated:
            self.confidence = 0.
            self.geometry = self.minimum
            return self.minimum
        if view.found:
            self.confidence = min(1., self.confidence + dt / .65)
            geometry = self.target(view, width=width, steady=True)
            lag = .16 if geometry < self.geometry else .35
            self.geometry += -math.expm1(-dt / lag) * (geometry - self.geometry)
        else:
            self.confidence = max(0., self.confidence - dt / .5)
        fraction = clip((self.confidence - .12) / .74, 0., 1.)
        return min(self.geometry, self.minimum + fraction * (self.maximum - self.minimum))


class Perturbation:
    """Steering offsets of random sign, size and length at random times; zero in between."""

    def __init__(self, rng, *, interval_s=(2., 5.), frames=(3, 8), magnitude=(.3, .8), enabled: bool = True):
        self.rng = rng
        self.interval_s, self.frames, self.magnitude = tuple(interval_s), tuple(frames), tuple(magnitude)
        if any(len(values) != 2 or not all(math.isfinite(float(v)) for v in values)
               for values in (self.interval_s, self.frames, self.magnitude)) \
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in self.frames) \
                or not (0 < self.interval_s[0] <= self.interval_s[1] and 1 <= self.frames[0] <= self.frames[1]
                and 0 <= self.magnitude[0] <= self.magnitude[1]):
            raise ValueError("perturbation ranges must be ordered and positive")
        self.enabled = bool(enabled)
        self.pulses = 0
        self.reset(0.)

    def reset(self, now: float) -> None:
        self.left = 0
        self.value = 0.
        self.next_at = now + self.rng.uniform(*self.interval_s)

    def hold(self, now: float) -> None:
        """No disturbance now: a pulse under way ends, and the next one waits at least the shortest interval."""
        self.left = 0
        self.next_at = max(self.next_at, now + self.interval_s[0])

    def offset(self, now: float) -> float:
        """The offset for the frame at ``now``; call once per frame."""
        if not self.enabled:
            return 0.
        if self.left > 0:
            self.left -= 1
            if self.left == 0:
                self.next_at = now + self.rng.uniform(*self.interval_s)
            return self.value
        if now >= self.next_at:
            self.left = self.rng.randint(*self.frames) - 1
            self.value = self.rng.choice((-1., 1.)) * self.rng.uniform(*self.magnitude)
            self.pulses += 1
            if self.left == 0:
                self.next_at = now + self.rng.uniform(*self.interval_s)
            return self.value
        return 0.
