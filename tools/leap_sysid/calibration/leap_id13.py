"""Offline LEAP conversion. No device access or command transmission."""
import math
from operator import index

TURN = 4096
RAD = math.tau / TURN
LIMITS = (-0.349, 2.094)  # th_axl in leap_rh_mjx.xml, not mechanical stops
LOW = math.ceil(LIMITS[0] / RAD)
HIGH = math.floor(LIMITS[1] / RAD)


def decode(motor_id, count):
    """Signed Present Position counts to radians in motor ID order."""
    motor_id, count = index(motor_id), index(count)
    if not 0 <= motor_id < 16:
        raise ValueError("unknown motor ID")
    if motor_id == 13:
        return ((count + 2048) % TURN - 2048) * RAD
    return (count - 2048) * RAD


def preview_goal13(target_rad, *, present_count):
    """Mode 5, normal drive. Return signed ticks only, never send.
    Anchor to the current turn, never wrap the target independently.
    This is a coordinate transform, not a motion controller.
    """
    current = index(present_count)
    lo, hi = LIMITS
    if not lo <= target_rad <= hi:
        raise ValueError("target outside th_axl model range")
    if not lo <= decode(13, current) <= hi:
        raise ValueError("present position outside th_axl model range")
    turn_origin = ((current + 2048) // TURN) * TURN
    tick = min(HIGH, max(LOW, round(target_rad / RAD)))
    goal = turn_origin + tick
    if max(abs(current), abs(goal)) > 1048575:
        raise ValueError("mode 5 position outside register range")
    return goal
