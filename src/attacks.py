"""HT attack runs: one time-based trigger + one payload in one device.

Payloads:
  sensor spoof: tank level seen by the controlling PLC set to 0.3 m -> pump/valve stays on.
    #3  -> T1 (PU1/PU2)
    #9  -> T2 (V2)
    #14 -> T4 (PU6/PU7)   [BATADAL says "T6"; no actuator depends on T6 -> T4 as in Erba et al.]
  actuator:
    #5  -> PU7 speed 0.9
    #10, #11 -> PU3 forced on (windows at 240 h and 520 h)
SCADA records true values. Concealment variants of #3: cap or replay of the recorded T1 level.
"""
import os
import pandas as pd
from ht_harness import simulate, ROOT

OUT = os.path.join(ROOT, "data", "sim")
LOW_CONST = 0.3
SLOW_FACTOR = 0.9       # #5: 0.9 of PU7 nominal speed
DUR = 72
# concealment variants
OFFSET_CAP = 4.5
REPLAY_LAG = 24
PLC2_CHANNELS = {"L_T1"}


def make_hooks(active_fn, target_tank=None, low=LOW_CONST,
               slow_pump=None, slow_factor=SLOW_FACTOR, force_pump=None,
               conceal=None):
    """HT hooks. conceal=None -> SCADA gets true values."""
    hist = {}

    def plc_read(hour, tank, true_level):
        if target_tank and tank == target_tank and active_fn(hour, true_level):
            return low
        return true_level

    def actuator(hour, act, status):
        if force_pump and act == force_pump and active_fn(hour, None):
            return 1
        return status

    def pump_speed(hour, act, speed):
        if slow_pump and act == slow_pump and active_fn(hour, None):
            return slow_factor
        return 1.0

    def scada(hour, col, value):
        on = active_fn(hour, value)
        if conceal == "replay_constrained" and col in PLC2_CHANNELS:
            rep = hist.get((col, hour - REPLAY_LAG), value) if on else value
            hist[(col, hour)] = rep
            return rep
        if conceal == "offset" and col == "L_T1" and on:
            return min(value, OFFSET_CAP)
        return value

    hooks = {"plc_read": plc_read, "scada": scada,
             "flag": lambda h: 1 if active_fn(h, None) else 0}
    if force_pump:
        hooks["actuator"] = actuator
    if slow_pump:
        hooks["pump_speed"] = pump_speed
    return hooks


def window_trigger(start):
    return lambda h, _: start <= h < start + DUR


def gen(**kw):
    active = kw.pop("active")
    return simulate(days=28, hooks=make_hooks(active, **kw))


def _save(name, df):
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    w = df[df.ATT_FLAG == 1]
    b = int(w.index[0]) if len(w) else -1
    print(f"{name:22s} start={b:4d} duration={len(w):3d}")


def main():
    _save("a3_t1_sensor",  gen(active=window_trigger(240), target_tank="T1"))
    _save("a9_t2_sensor",  gen(active=window_trigger(240), target_tank="T2"))
    _save("a14_t4_sensor", gen(active=window_trigger(240), target_tank="T4"))
    _save("a5_pu7_slow",   gen(active=window_trigger(240), slow_pump="PU7"))
    _save("a10_pu3_force", gen(active=window_trigger(240), force_pump="PU3"))
    _save("a11_pu3_force", gen(active=window_trigger(520), force_pump="PU3"))

    _save("conceal_offset",     gen(active=window_trigger(240), target_tank="T1", conceal="offset"))
    _save("conceal_constrained", gen(active=window_trigger(240), target_tank="T1", conceal="replay_constrained"))


if __name__ == "__main__":
    main()
