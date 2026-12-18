"""Task 1.9 – seq_train / seq_eval (plan 2.3.4). Left-padding with 0; item_idx>=1."""
import numpy as np
import pandas as pd
import pyarrow as pa


def seq_train(fit: pd.DataFrame, max_len: int) -> pd.DataFrame:
    f = fit.sort_values(["user_idx", "seq_pos"])
    rows = []
    for u, g in f.groupby("user_idx", sort=True):
        if len(g) < 2:
            continue
        g = g.iloc[-(max_len + 1):]
        rows.append((u, g.item_idx.to_numpy("int32"), g.rating.to_numpy("int8"), g.ts.to_numpy("int64"),
                     (g.label == "pos").to_numpy("int8"), len(g)))
    df = pd.DataFrame(rows, columns=["user_idx", "item_seq", "rating_seq", "ts_seq", "loss_mask", "seq_len"])
    df["user_idx"] = df.user_idx.astype("int32"); df["seq_len"] = df.seq_len.astype("int16")
    for c in ["item_seq", "rating_seq", "ts_seq", "loss_mask"]:
        df[c] = df[c].map(list)
    return df


def seq_eval(fit: pd.DataFrame, users, max_len: int) -> pd.DataFrame:
    users = np.unique(np.asarray(users))
    f = fit[fit.user_idx.isin(users)].sort_values(["user_idx", "seq_pos"])
    n = len(users)
    items = np.zeros((n, max_len), "int32"); rat = np.zeros((n, max_len), "int8")
    ln = np.zeros(n, "int16"); last = np.zeros(n, "int64")
    pos = {u: i for i, u in enumerate(users)}
    for u, g in f.groupby("user_idx"):
        g = g.iloc[-max_len:]; k = len(g); r = pos[u]
        items[r, -k:] = g.item_idx.to_numpy(); rat[r, -k:] = g.rating.to_numpy()
        ln[r] = k; last[r] = g.ts.iloc[-1]
    fl = lambda a: pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), max_len)
    return pa.table({"user_idx": pa.array(users.astype("int32")), "input_seq": fl(items), "input_rating": fl(rat),
                     "input_len": pa.array(ln), "last_ts": pa.array(last)}).to_pandas()
