"""Detection with an AEED-style autoencoder (Taormina & Galelli 2018, official code structure).

Training: clean (attack-free) baseline SCADA data.
Test    : each attack/HT version. The autoencoder sees ONLY the SCADA columns
          (TRUE_L_* hidden), i.e. it detects on the reported data.

Metrics: recall, precision, F1, false positive rate (on clean data),
         time to detection (hours from attack start to first alarm).

Architecture as in AEED: nI=43 inputs, nH=3 hidden layers, cf=2.5 compression, tanh, MSE,
MinMax scaling, threshold = 0.995 quantile of mean validation error, window=3 average.
"""
import os
# --- FULL DETERMINISM: same code, same numbers (set BEFORE importing tf) ---
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from ht_harness import ROOT, COLS, simulate

SIM = os.path.join(ROOT, "data", "sim")
SENSOR_COLS = COLS  # 43 SCADA channels; excludes TRUE_L_* and ATT_FLAG

# single thread (multi-threading changes floating-point summation order)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass
random.seed(0)
np.random.seed(0)
tf.random.set_seed(0)


def add_noise(df, scale=0.01, seed=0, ref_std=None):
    """Small Gaussian noise to mimic real SCADA.
    Noise scale comes from a fixed reference std (clean baseline), so a channel whose std
    grows under attack (e.g. F_PU3) gets no extra noise."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for c in SENSOR_COLS:
        s = ref_std[c] if ref_std is not None else df[c].std()
        if s > 0:
            out[c] = df[c] + rng.normal(0, scale * s, len(df))
    return out


def build_ae(nI, nH=3, cf=2.5):
    temp = [int(v) for v in np.linspace(nI, nI / cf, nH + 1)]
    enc, dec = temp[1:], temp[:-1][::-1]
    inp = keras.Input(shape=(nI,))
    x = inp
    for sz in enc:
        x = layers.Dense(sz, activation="tanh")(x)
    for sz in dec:
        x = layers.Dense(sz, activation="tanh")(x)
    m = keras.Model(inp, x)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def main():
    # --- training data: long clean baseline ---
    train_path = os.path.join(SIM, "baseline_long.csv")
    if not os.path.exists(train_path):
        simulate(days=120).to_csv(train_path, index=False)
    train_raw = pd.read_csv(train_path)
    REF_STD = train_raw[SENSOR_COLS].std()   # noise scale FIXED from the clean baseline
    dtrain = add_noise(train_raw, seed=1, ref_std=REF_STD)

    scaler = MinMaxScaler()
    X = pd.DataFrame(scaler.fit_transform(dtrain[SENSOR_COLS]), columns=SENSOR_COLS)
    X1, X2 = train_test_split(X, test_size=0.33, random_state=42)

    ae = build_ae(X.shape[1])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                        min_delta=1e-5, restore_best_weights=True)]
    ae.fit(X1.values, X1.values, epochs=300, batch_size=32, shuffle=True,
           validation_data=(X2.values, X2.values), callbacks=cb, verbose=0)

    val_pred = ae.predict(X2.values, verbose=0)
    val_err = ((X2.values - val_pred) ** 2).mean(axis=1)
    theta = np.quantile(val_err, 0.995)
    WIN = 3
    print(f"trained. theta={theta:.3e}")

    def evaluate(name):
        d = pd.read_csv(os.path.join(SIM, f"{name}.csv"))
        dn = add_noise(d, seed=7, ref_std=REF_STD)
        Xt = pd.DataFrame(scaler.transform(dn[SENSOR_COLS]), columns=SENSOR_COLS)
        pred = ae.predict(Xt.values, verbose=0)
        err = pd.Series(((Xt.values - pred) ** 2).mean(axis=1))
        err_s = err.rolling(WIN).mean()
        flag = (err_s > theta).astype(int).fillna(0)
        y = d["ATT_FLAG"].values
        atk = y == 1
        clean = y == 0
        TP = int((flag[atk] == 1).sum()); FN = int((flag[atk] == 0).sum())
        FP = int((flag[clean] == 1).sum()); TN = int((flag[clean] == 0).sum())
        rec = TP / (TP + FN) if TP + FN else 0
        prec = TP / (TP + FP) if TP + FP else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        fpr = FP / (FP + TN) if FP + TN else 0
        # time to detection
        ttd = None
        if atk.any():
            a_idx = np.where(atk)[0]
            start = a_idx[0]
            fired = np.where((flag.values == 1) & atk)[0]
            ttd = int(fired[0] - start) if len(fired) else None
        return dict(name=name, TP=TP, FN=FN, FP=FP, TN=TN,
                    recall=rec, precision=prec, f1=f1, fpr=fpr,
                    ttd=ttd, err=err_s, y=y)

    names = ["a3_t1_sensor", "a9_t2_sensor", "a14_t4_sensor",
             "a5_pu7_slow", "a10_pu3_force", "a11_pu3_force"]
    res = [evaluate(n) for n in names]

    tbl = pd.DataFrame([{k: r[k] for k in ["name", "recall", "precision", "f1", "fpr", "ttd",
                                           "TP", "FN", "FP"]} for r in res])
    tbl[["recall", "precision", "f1", "fpr"]] = tbl[["recall", "precision", "f1", "fpr"]].round(3)
    tbl.to_csv(os.path.join(SIM, "detection_results.csv"), index=False)
    print(tbl.to_string(index=False))

    # --- concealment variants of #3 ---
    print("\nconcealment (#3):")
    comp = {"conceal_offset": "cap (L_T1)",
            "conceal_constrained": "replay (L_T1)"}
    comp_rows = []
    for nm, lbl in comp.items():
        r = evaluate(nm)
        print(f"  {lbl:52s} recall={r['recall']:.3f} ttd={r['ttd']} FP={r['FP']}")
        comp_rows.append({"style": lbl, "recall": round(r["recall"], 3),
                          "ttd": r["ttd"], "FP": r["FP"], "f1": round(r["f1"], 3)})
    pd.DataFrame(comp_rows).to_csv(os.path.join(SIM, "concealment_comparison.csv"), index=False)


if __name__ == "__main__":
    main()
