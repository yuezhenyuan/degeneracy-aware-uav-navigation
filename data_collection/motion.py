"""Pure kinematics: integrate smooth VELOCITY ramps analytically, no ROS.

Each segment is a quintic smoothstep velocity interpolation. Position, velocity
and acceleration are derivatives of the SAME polynomial; no velocity jumps.
Yaw uses the existing simulator's quintic position profile (see sensor_node).
"""
import math


def step(u):
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def step_integral(u):
    return 2.5 * u**4 - 3 * u**5 + u**6


def segment(t, duration, v0, v1):
    u = max(0., min(1., t / duration))
    delta = v1 - v0
    position = duration * (v0 * u + delta * step_integral(u))
    velocity = v0 + delta * step(u)
    acceleration = delta / duration * (30 * u**2 - 60 * u**3 + 30 * u**4)
    return position, velocity, acceleration


def sample(motion, elapsed):
    t = elapsed - motion['dwell_s']
    if t < 0:
        return 0., 0., 0.
    p = 0.
    for s in motion['segments']:
        if t < s['duration_s']:
            local, v, a = segment(t, s['duration_s'], s['v0_mps'], s['v1_mps'])
            return p + local, v, a
        p += .5 * (s['v0_mps'] + s['v1_mps']) * s['duration_s']
        t -= s['duration_s']
    return p, 0., 0.


def yaw_state(motion, elapsed):
    """Offline check of the existing yaw_profile contract: angle and rate."""
    yaw = motion['yaw']
    u = max(0., min(1., (elapsed - yaw['start_s']) / yaw['duration_s']))
    angle = math.radians(yaw['degrees'])
    return angle * step(u), angle / yaw['duration_s'] * (30*u**2 - 60*u**3 + 30*u**4)


def segments(kind, speed, distance, max_acceleration):
    def ramp(a, b):
        # Max smoothstep derivative is 1.875. Round UP to a 200 Hz period.
        duration = max(.005, math.ceil(1.875 * abs(b - a) / max_acceleration * 200) / 200)
        return dict(duration_s=duration, v0_mps=a, v1_mps=b)

    def hold(v, duration):
        return dict(duration_s=duration, v0_mps=v, v1_mps=v)

    if kind == 'constant':
        before, cruise, after = [ramp(0, speed)], speed, [ramp(speed, 0)]
    elif kind == 'accelerate_cruise':
        before = [ramp(0, .5 * speed), hold(.5 * speed, 3), ramp(.5 * speed, speed)]
        cruise, after = speed, [ramp(speed, 0)]
    elif kind == 'piecewise':
        before = [ramp(0, speed), hold(speed, 4), ramp(speed, .55 * speed),
                  hold(.55 * speed, 5), ramp(.55 * speed, .85 * speed)]
        cruise, after = .85 * speed, [ramp(.85 * speed, 0)]
    else:
        raise ValueError('Unknown velocity process: ' + kind)
    used = sum(.5 * (s['v0_mps'] + s['v1_mps']) * s['duration_s'] for s in before + after)
    duration = (distance - used) / cruise
    if duration < 1:
        raise ValueError('Insufficient travel distance for smooth ramps and >=1s cruise')
    return before + [hold(cruise, duration)] + after


def validate(motion, limits):
    previous = 0.
    distance = 0.
    for s in motion['segments']:
        dt, a, b = s['duration_s'], s['v0_mps'], s['v1_mps']
        if not all(math.isfinite(v) for v in (dt, a, b)) or dt <= 0 or abs(a - previous) > 1e-10:
            raise ValueError('Invalid/discontinuous velocity segments')
        if min(a, b) < 0 or max(a, b) > max(limits['speed_mps'].values()) + 1e-9:
            raise ValueError('Speed outside configured bounds')
        if 1.875 * abs(b - a) / dt > limits['max_acceleration_mps2'] + 1e-9:
            raise ValueError('Acceleration outside configured bounds')
        distance += dt * .5 * (a + b)
        previous = b
    if previous != 0 or abs(distance - motion['distance_m']) > 1e-8:
        raise ValueError('Motion does not stop at the declared endpoint')
    if not limits['distance_m'][0] <= distance <= limits['distance_m'][1]:
        raise ValueError('Distance outside configured bounds')
    if abs(motion['yaw']['degrees']) * math.pi / 180 * 1.875 / motion['yaw']['duration_s'] > limits['max_yaw_rate_radps']:
        raise ValueError('Yaw rate outside configured bound')
