"""Measuring-device variant of #3/#9/#14: HT on the measurement path (e.g. PLC2 for T1).

Payload: reported level = min(true level, CAP). The same value goes to the controlling PLC and
to SCADA (one trigger, one payload). For T1, CAP < 4.5 -> PU2 never stops (off-threshold 4.5),
PU1 never stops (6.3). AEED is trained as in detector.py; a3_t1_sensor is re-scored as a check.
Run from the repo root: python src/source_cap.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import detector as D  # determinism settings are applied on import
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from ht_harness import simulate
from attacks import window_trigger

# event -> (tank, cap). Cap = just below the off-threshold of the pump/valve reading that tank
# (ht_harness RULES): T1: PU2 4.5; T2: V2 5.5; T4: PU6 3.5.
RUNS = {"a3_t1": ("T1", 4.4), "a9_t2": ("T2", 5.4), "a14_t4": ("T4", 3.4)}


def cap_hooks(active, tank, cap):
    def plc_read(hour, tk, lv):
        return min(lv, cap) if tk == tank and active(hour, lv) else lv

    def scada(hour, col, v):
        return min(v, cap) if col == "L_" + tank and active(hour, v) else v

    return {"plc_read": plc_read, "scada": scada,
            "flag": lambda h: 1 if active(h, None) else 0}


def main():
    TOP = {"T1": 6.5, "T2": 5.9, "T4": 4.7}
    for nm, (tk, c) in RUNS.items():
        df = simulate(days=28, hooks=cap_hooks(window_trigger(240), tk, c))
        df.to_csv(os.path.join(D.SIM, f"{nm}_sourcecap.csv"), index=False)
        w = df[df.ATT_FLAG == 1]
        full = w.index[w[f"TRUE_L_{tk}"] >= TOP[tk] - 0.01] - w.index[0]
        print(f"{nm}: cap {c}, true {tk} max {w[f'TRUE_L_{tk}'].max():.2f}, "
              f"SCADA max {w[f'L_{tk}'].max():.2f}, full hours {list(full)}")

    # --- AEED: same training as detector.py main() ---
    tr = pd.read_csv(os.path.join(D.SIM, "baseline_long.csv"))
    ref = tr[D.SENSOR_COLS].std()
    dtr = D.add_noise(tr, seed=1, ref_std=ref)
    sc = MinMaxScaler()
    X = pd.DataFrame(sc.fit_transform(dtr[D.SENSOR_COLS]), columns=D.SENSOR_COLS)
    X1, X2 = train_test_split(X, test_size=0.33, random_state=42)
    ae = D.build_ae(X.shape[1])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, min_delta=1e-5,
                                        restore_best_weights=True)]
    ae.fit(X1.values, X1.values, epochs=300, batch_size=32, shuffle=True,
           validation_data=(X2.values, X2.values), callbacks=cb, verbose=0)
    ve = ((X2.values - ae.predict(X2.values, verbose=0)) ** 2).mean(axis=1)
    theta = np.quantile(ve, 0.995)

    rows = []
    for name in ["a3_t1_sensor", "a9_t2_sensor", "a14_t4_sensor"] + [f"{nm}_sourcecap" for nm in RUNS]:
        d = pd.read_csv(os.path.join(D.SIM, f"{name}.csv"))
        dn = D.add_noise(d, seed=7, ref_std=ref)
        Xt = sc.transform(dn[D.SENSOR_COLS])
        err = pd.Series(((Xt - ae.predict(Xt, verbose=0)) ** 2).mean(axis=1)).rolling(3).mean()
        flag = (err > theta).astype(int).fillna(0).values
        atk = d.ATT_FLAG.values == 1
        tp = int(flag[atk].sum()); fp = int(flag[~atk].sum())
        fired = np.where((flag == 1) & atk)[0]
        ttd = int(fired[0] - np.where(atk)[0][0]) if len(fired) else None
        rows.append(dict(name=name, recall=round(tp / atk.sum(), 3), ttd=ttd, TP=tp, FP=fp))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D.SIM, "sourcecap_results.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
