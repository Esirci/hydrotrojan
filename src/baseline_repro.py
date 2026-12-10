"""Reproduce the AEED baseline on ORIGINAL BATADAL data with the official notebook settings.

Same as the upstream AEED notebook (aeed_BATADAL.ipynb):
  - train dataset03, test dataset04 and test_dataset.
  - params nH=3, cf=2.5, tanh; epochs=500, batch=32, shuffle=False,
    EarlyStopping(patience=3, min_delta=1e-4) + ReduceLROnPlateau.
  - theta = 0.995 quantile of mean validation error; window=3; average=True.
Also: AUC (threshold-free) and BEST F1 over a threshold sweep.
Expected (notebook): dataset04 F1~0.73, test_dataset F1~0.78.
"""
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, auc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
SIM = os.path.join(ROOT, "data", "sim")
np.random.seed(0); tf.random.set_seed(0)


def load(name, sub=""):
    p = os.path.join(RAW, sub, name) if sub else os.path.join(RAW, name)
    d = pd.read_csv(p, skipinitialspace=True)
    d.columns = d.columns.str.strip()
    return d


def build_ae(nI, nH=3, cf=2.5):
    temp = [int(v) for v in np.linspace(nI, nI / cf, nH + 1)]
    enc, dec = temp[1:], temp[:-1][::-1]
    inp = keras.Input(shape=(nI,)); x = inp
    for s in enc:
        x = layers.Dense(s, activation="tanh")(x)
    for s in dec:
        x = layers.Dense(s, activation="tanh")(x)
    m = keras.Model(inp, x)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def main():
    tr = load("BATADAL_dataset03.csv")
    te1 = load("BATADAL_dataset04.csv")
    te2 = load("BATADAL_test_dataset.csv", sub="test")
    cols = [c for c in tr.columns if c not in ("DATETIME", "ATT_FLAG")]
    print(f"inputs nI={len(cols)}")

    sc = MinMaxScaler()
    X = pd.DataFrame(sc.fit_transform(tr[cols]), columns=cols)
    X1, X2 = train_test_split(X, test_size=0.33, random_state=42)

    ae = build_ae(len(cols))
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, min_delta=1e-4,
                                         restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1,
                                             min_delta=1e-4)]
    ae.fit(X1.values, X1.values, epochs=500, batch_size=32, shuffle=False,
           validation_data=(X2.values, X2.values), callbacks=cbs, verbose=0)

    verr = pd.Series(((X2.values - ae.predict(X2.values, verbose=0)) ** 2).mean(axis=1))

    def errors(df):
        Xt = sc.transform(df[cols])
        return pd.Series(((Xt - ae.predict(Xt, verbose=0)) ** 2).mean(axis=1))

    def scores_at(err, y, theta, win=3):
        yhat = (err.rolling(win).mean() > theta).astype(int).fillna(0)
        return (recall_score(y, yhat, zero_division=0),
                precision_score(y, yhat, zero_division=0),
                f1_score(y, yhat, zero_division=0), yhat)

    def roc_auc(err, y, win=3):
        qs = np.linspace(0.8, 1.0, 51)
        pts = [(1, 1)]
        for q in qs:
            th = verr.quantile(q)
            yhat = (err.rolling(win).mean() > th).astype(int).fillna(0)
            cm = confusion_matrix(y, yhat, labels=[0, 1])
            TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
            fpr = FP / (FP + TN) if FP + TN else 0
            tpr = TP / (TP + FN) if TP + FN else 0
            pts.append((fpr, tpr))
        pts.append((0, 0))
        pts = sorted(set(pts))
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return auc(xs, ys)

    def best_f1(err, y, win=3):
        best = (0, None)
        for q in np.linspace(0.90, 0.9999, 60):
            th = verr.quantile(q)
            yhat = (err.rolling(win).mean() > th).astype(int).fillna(0)
            f = f1_score(y, yhat, zero_division=0)
            if f > best[0]:
                best = (f, q)
        return best

    theta = verr.quantile(0.995)
    datasets = [("dataset04", te1)]
    if "ATT_FLAG" in te2.columns:
        datasets.append(("test_dataset", te2))
    else:
        print("note: test_dataset.csv has no ATT_FLAG -> not scored")
    rows = []
    for nm, df in datasets:
        y = (df["ATT_FLAG"].values == 1).astype(int)
        err = errors(df)
        rec, prec, f1 = scores_at(err, y, theta)[:3]
        a = roc_auc(err, y)
        bf1, bq = best_f1(err, y)
        rows.append(dict(dataset=nm, recall=round(rec, 3), precision=round(prec, 3),
                         f1_fixed_threshold=round(f1, 3), auc=round(a, 3),
                         best_f1=round(bf1, 3), best_q=round(bq, 4)))
        print(f"{nm:14s} recall={rec:.3f} precision={prec:.3f} F1(0.995)={f1:.3f} "
              f"AUC={a:.3f} bestF1={bf1:.3f} (q={bq:.4f})")

    pd.DataFrame(rows).to_csv(os.path.join(SIM, "baseline_repro.csv"), index=False)
    print("\nsaved: data/sim/baseline_repro.csv")
    print("notebook reference: dataset04 F1~0.73 (test_dataset unlabeled in this release)")


if __name__ == "__main__":
    main()
