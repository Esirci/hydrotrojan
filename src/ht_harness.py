"""ht_harness: closed-loop C-Town testbed with HT hooks (EPANET step by step + Python PLC logic).

[CONTROLS] in the INP are deleted; the same thresholds run as PLCs in Python.
So the value passed between PLCs and the value sent to SCADA can be changed separately
(the HT behavior model attaches to these hooks).

Output: hourly BATADAL variables (DATETIME + 43 SCADA channels + TRUE_L_* + ATT_FLAG).
"""
import os
import numpy as np
import pandas as pd
from epyt import epanet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "data", "net", "CTOWN.INP")

TANKS = [f"T{i}" for i in range(1, 8)]
PUMPS = [f"PU{i}" for i in range(1, 12)]
JUNCS = ["J280", "J269", "J300", "J256", "J289", "J415",
         "J302", "J306", "J307", "J317", "J14", "J422"]
COLS = ([f"L_{t}" for t in TANKS]
        + [c for p in PUMPS for c in (f"F_{p}", f"S_{p}")]
        + ["F_V2", "S_V2"] + [f"P_{j}" for j in JUNCS])

# PLC rules: actuator -> (tank read, on-threshold, off-threshold)
# Same thresholds as INP [CONTROLS] (structure of Taormina 2018 Table 1).
RULES = {
    "PU1": ("T1", 4.0, 6.3), "PU2": ("T1", 1.0, 4.5),
    "V2":  ("T2", 0.5, 5.5),
    "PU4": ("T3", 3.0, 5.3), "PU5": ("T3", 1.0, 3.5),
    "PU6": ("T4", 2.0, 3.5), "PU7": ("T4", 3.0, 4.5),
    "PU8": ("T5", 1.5, 4.0),
    "PU10": ("T7", 2.5, 4.8), "PU11": ("T7", 1.0, 3.0),
}
# Actuators open at start (INP [STATUS])
INIT_OPEN = {"PU2"}  # others start closed; thresholds correct them at the first step


def plc_step(level_read, state):
    """On/off decision per actuator. level_read[tank] = level SEEN by the PLC."""
    new = dict(state)
    for act, (tank, lo, hi) in RULES.items():
        lv = level_read[tank]
        if lv <= lo:
            new[act] = 1
        elif lv >= hi:
            new[act] = 0
        # in between: keep state (hysteresis)
    return new


def simulate(days=28, seed=0, hooks=None, start="2016-07-04 00:00"):
    """Closed-loop simulation.

    hooks: optional dict. Called at each step; can change a sensor/communication value:
       - 'plc_read(t_hour, tank, true_level) -> seen_level'      (to the PLC)
       - 'actuator(t_hour, act, status) -> status'               (applied command)
       - 'pump_speed(t_hour, pump, speed) -> speed'              (relative speed when on)
       - 'scada(t_hour, col, true_value) -> reported_value'      (to SCADA)
       - 'flag(t_hour) -> 0/1'                                    (attack label)
    The HT behavior model is given through these hooks.
    """
    hooks = hooks or {}
    rng = np.random.default_rng(seed)
    d = epanet(INP, display_msg=False)
    try:
        d.deleteControls()
    except Exception:
        pass
    d.setTimeHydraulicStep(900)
    d.setTimeReportingStep(3600)
    d.setTimeSimulationDuration(days * 24 * 3600)

    ti = {t: d.getNodeIndex(t) for t in TANKS}
    elev = {t: d.getNodeElevations(ti[t]) for t in TANKS}
    li = {p: d.getLinkIndex(p) for p in PUMPS}
    li["V2"] = d.getLinkIndex("V2")
    ji = {j: d.getNodeIndex(j) for j in JUNCS}

    # initial actuator state
    state = {a: (1 if a in INIT_OPEN else 0) for a in list(RULES) + ["PU3", "PU9"]}

    d.openHydraulicAnalysis()
    d.initializeHydraulicAnalysis()
    rows, times = [], []
    t0 = pd.Timestamp(start)
    tstep = 1
    last_hour = -1
    while tstep > 0:
        t = d.runHydraulicAnalysis()
        hour = int(t // 3600)
        # true tank levels
        head = d.getNodeHydraulicHead()
        true_lv = {tk: float(head[ti[tk] - 1] - elev[tk]) for tk in TANKS}
        # level seen by the PLC (hardware hook)
        read_lv = dict(true_lv)
        if "plc_read" in hooks:
            for tk in TANKS:
                read_lv[tk] = hooks["plc_read"](hour, tk, read_lv[tk])
        # PLC decision and actuator update
        state = plc_step(read_lv, state)
        # apply actuator command (+ hardware actuator hooks: force on/off, limit speed)
        # IMPORTANT: a forced value is NOT written to the CONTROLLER state; it goes only to the
        # applied command. So the payload is released when the trigger ends (PU3 is not in RULES,
        # yet its state stays 0 outside the window). 'applied' goes to EPANET and to SCADA S_*/F_*.
        apply_acts = list(RULES) + ["PU3", "PU9"]
        applied = {}
        for act in apply_acts:
            if act not in li:
                continue
            st = state.get(act, 0)
            if "actuator" in hooks:
                st = hooks["actuator"](hour, act, st)
            applied[act] = st
            idx = li[act]
            # EPANET pump: ON = setLinkSettings(speed) [sp=1.0 normal], OFF = setLinkStatus(0).
            # (setLinkStatus(1) resets speed to 1.0, so use setLinkSettings when a speed hook is set.)
            if "pump_speed" in hooks and act in PUMPS:
                if int(st) == 1:
                    d.setLinkSettings(idx, float(hooks["pump_speed"](hour, act, 1.0)))
                else:
                    d.setLinkStatus(idx, 0)
            else:
                d.setLinkStatus(idx, int(st))

        # one SCADA sample per hour
        if t % 3600 == 0 and hour != last_hour:
            last_hour = hour
            flows = d.getLinkFlows()
            pres = d.getNodePressure()
            row = {}
            for tk in TANKS:
                row[f"L_{tk}"] = true_lv[tk]
                row[f"TRUE_L_{tk}"] = true_lv[tk]  # true level before concealment (for figures)
            for p in PUMPS:
                row[f"F_{p}"] = float(flows[li[p] - 1])
                row[f"S_{p}"] = float(applied.get(p, 0))
            row["F_V2"] = float(flows[li["V2"] - 1])
            row["S_V2"] = float(applied.get("V2", 0))
            for j in JUNCS:
                row[f"P_{j}"] = float(pres[ji[j] - 1])
            # SCADA concealment hook (real SCADA columns only; not TRUE_L_*)
            if "scada" in hooks:
                for c in COLS:
                    row[c] = hooks["scada"](hour, c, row[c])
            row["ATT_FLAG"] = hooks["flag"](hour) if "flag" in hooks else 0
            rows.append(row)
            times.append(t0 + pd.Timedelta(hours=hour))
        tstep = d.nextHydraulicAnalysisStep()
    d.closeHydraulicAnalysis()
    d.unload()
    true_cols = [f"TRUE_L_{t}" for t in TANKS]
    df = pd.DataFrame(rows)[COLS + true_cols + ["ATT_FLAG"]]
    df.insert(0, "DATETIME", [t.strftime("%d/%m/%y %H") for t in times])
    return df


if __name__ == "__main__":
    df = simulate(days=28)
    out = os.path.join(ROOT, "data", "sim", "baseline.csv")
    df.to_csv(out, index=False)
    print("baseline:", df.shape, "->", out)
    print(df[[f"L_T{i}" for i in range(1, 8)]].describe().loc[["min", "mean", "max"]].round(2).to_string())
