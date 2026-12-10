# HT attack scenarios

One trigger and one payload in one device. Trigger: time-based counter (RS232-T500 style), fires at hour H; payload active for 72 h. Runs: 28 days, hourly SCADA.

## Control path (`attacks.py`)

SCADA records true values.

| Event | Device | H | Payload | CSV |
|---|---|---|---|---|
| #3 | PLC1 (T1 for PU1/PU2) | 240 | T1 read as 0.3 m | `a3_t1_sensor.csv` |
| #9 | PLC3 (T2 for V2) | 240 | T2 read as 0.3 m | `a9_t2_sensor.csv` |
| #14 | PLC3 (T4 for PU6/PU7) | 240 | T4 read as 0.3 m | `a14_t4_sensor.csv` |
| #5 | PU7 drive | 240 | speed 0.9 while on | `a5_pu7_slow.csv` |
| #10 | PU3 output | 240 | forced on | `a10_pu3_force.csv` |
| #11 | PU3 output | 520 | forced on | `a11_pu3_force.csv` |

Concealment on #3, recorded T1 level capped or replayed: `conceal_offset.csv`, `conceal_constrained.csv`.

## Level sensor (`source_cap.py`)

The measuring device reports min(level, cap) to both the PLC and SCADA. H = 240.

| Event | Device | Cap | CSV |
|---|---|---|---|
| #3 | PLC2 (T1) | 4.4 m | `a3_t1_sourcecap.csv` |
| #9 | PLC3 (T2) | 5.4 m | `a9_t2_sourcecap.csv` |
| #14 | PLC6 (T4) | 3.4 m | `a14_t4_sourcecap.csv` |
