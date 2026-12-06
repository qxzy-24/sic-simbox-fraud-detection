from pathlib import Path
import time
from typing import Iterator, Optional, Union

import pandas as pd


def prepare_replay_df(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    run_col: str = "run_id",
    sim_col: str = "sim_id",
    caller_col: str = "caller_id",
    run_id: Optional[Union[str, int]] = None,
    sim_id: Optional[Union[str, int]] = None,
    labels_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Filter, optionally attach caller fraud labels, and sort call records chronologically."""
    out = df.copy()

    if run_id is not None and run_col in out.columns:
        out = out[out[run_col] == run_id]

    actor_col = caller_col if caller_col in out.columns else (sim_col if sim_col in out.columns else None)

    if sim_id is not None and actor_col is not None:
        out = out[out[actor_col] == sim_id]

    if labels_df is not None and not labels_df.empty and actor_col is not None and sim_col in labels_df.columns:
        label_cols = [c for c in labels_df.columns if c not in {run_col, sim_col}]
        right = labels_df.copy()
        if run_col in out.columns and run_col in right.columns:
            merge_left = [run_col, actor_col]
            merge_right = [run_col, sim_col]
        else:
            merge_left = [actor_col]
            merge_right = [sim_col]

        right = right[merge_right + label_cols].drop_duplicates(subset=merge_right)
        out = out.merge(
            right,
            left_on=merge_left,
            right_on=merge_right,
            how="left",
            suffixes=("", "_label"),
        )
        for r_col in merge_right:
            if r_col not in merge_left and r_col in out.columns:
                out = out.drop(columns=[r_col])

    if timestamp_col in out.columns:
        out[timestamp_col] = pd.to_datetime(out[timestamp_col], utc=True, errors="coerce")
        out = out.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)

    return out


def stream_calls(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    run_col: str = "run_id",
    sim_col: str = "sim_id",
    caller_col: str = "caller_id",
    run_id: Optional[Union[str, int]] = None,
    sim_id: Optional[Union[str, int]] = None,
    labels_df: Optional[pd.DataFrame] = None,
    delay_seconds: float = 0.0,
    max_events: Optional[int] = None,
) -> Iterator[dict]:
    """Yield one call record dictionary at a time in timestamp order."""
    ordered = prepare_replay_df(
        df=df,
        timestamp_col=timestamp_col,
        run_col=run_col,
        sim_col=sim_col,
        caller_col=caller_col,
        run_id=run_id,
        sim_id=sim_id,
        labels_df=labels_df,
    )
    if max_events is not None:
        ordered = ordered.iloc[: max(0, int(max_events))]

    for idx, row in ordered.iterrows():
        if delay_seconds > 0 and idx > 0:
            time.sleep(delay_seconds)
        record = row.to_dict()
        if timestamp_col in record and pd.notna(record[timestamp_col]):
            record[timestamp_col] = pd.Timestamp(record[timestamp_col]).isoformat()
        yield record


def iter_replay_batches(
    df: pd.DataFrame,
    batch_size: int = 10,
    timestamp_col: str = "timestamp",
    run_col: str = "run_id",
    sim_col: str = "sim_id",
    caller_col: str = "caller_id",
    run_id: Optional[Union[str, int]] = None,
    sim_id: Optional[Union[str, int]] = None,
    labels_df: Optional[pd.DataFrame] = None,
) -> Iterator[pd.DataFrame]:
    """Yield chronological slices of call records for stepped replay."""
    step = max(1, int(batch_size))
    ordered = prepare_replay_df(
        df=df,
        timestamp_col=timestamp_col,
        run_col=run_col,
        sim_col=sim_col,
        caller_col=caller_col,
        run_id=run_id,
        sim_id=sim_id,
        labels_df=labels_df,
    )
    for start in range(0, len(ordered), step):
        yield ordered.iloc[start : start + step].copy()


def replay_csv(
    calls_path: Union[str, Path],
    labels_path: Optional[Union[str, Path]] = None,
    batch_size: Optional[int] = None,
    run_id: Optional[Union[str, int]] = None,
    sim_id: Optional[Union[str, int]] = None,
) -> Iterator[Union[dict, pd.DataFrame]]:
    """Convenience generator to replay a calls CSV (with optional sim_labels.csv)."""
    calls_df = pd.read_csv(calls_path)
    labels_df = pd.read_csv(labels_path) if labels_path is not None else None
    if batch_size is not None:
        return iter_replay_batches(
            calls_df,
            batch_size=batch_size,
            run_id=run_id,
            sim_id=sim_id,
            labels_df=labels_df,
        )
    return stream_calls(
        calls_df,
        run_id=run_id,
        sim_id=sim_id,
        labels_df=labels_df,
    )
