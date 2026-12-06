#!/usr/bin/env python3
"""Compare UOS release CSVs with a graph pool, rebuilding per-window data.

This independently computes the documented UOS packet aggregation. Node IDs
are mapped by sorting unicast addresses across each capture; graph nodes are
the addresses present in each time window. The inferred mapping is verified
through feature, label, and directed-edge comparisons rather than presumed
to represent physical devices. Do not modify either input.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iotj_data.pool import OBSERVED, SELF_LOOP, Pool

FEATURES = ["rank_mean", "dio_sent", "dao_sent", "dis_sent", "packet_sent_count",
            "packet_received_count", "interval_mean", "rdao_mean", "rdio_mean",
            "sdio_mean", "sdao_mean", "rank_min", "length_mean"]
OPTIONAL = ["Length", "Interval", "RDAO", "RDIO", "SDIO", "SDAO"]
MULTICAST = ("ff02", "ff03", "ff05")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def is_unicast(s: pd.Series) -> pd.Series:
    s = s.astype("string")
    return s.notna() & s.ne("") & ~s.str.lower().str.startswith(MULTICAST, na=False)


def prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [x.strip() for x in df.columns]
    needed = {"Time", "Source", "Destination", "Info"}
    if missing := needed - set(df.columns):
        raise ValueError(f"missing required columns {sorted(missing)}")
    for name in OPTIONAL:
        if name not in df:
            df[name] = 0.0
        df[name] = pd.to_numeric(df[name], errors="coerce").fillna(0.0)
    if "Rank" not in df:
        df["Rank"] = np.nan
    df["Rank"] = pd.to_numeric(df["Rank"], errors="coerce")
    df["Time"] = pd.to_numeric(df["Time"], errors="coerce").fillna(0.0)
    df["win"] = (df.Time // 10.0).astype(np.int64)
    info = df.Info.fillna("").astype(str)
    df["dio"] = info.str.contains("Information Object", regex=False).astype(int)
    df["dis"] = info.str.contains("Solicitation", regex=False).astype(int)
    df["dao"] = (info.str.contains("Advertisement", regex=False) & ~df["dio"].astype(bool) & ~df["dis"].astype(bool)).astype(int)
    df["attack"] = df["label"].astype(str).str.lower().eq("attack").astype(int) if "label" in df else 0
    return df


def build_tables(df: pd.DataFrame):
    src_ok, dst_ok = is_unicast(df.Source), is_unicast(df.Destination)
    addresses = sorted(set(df.loc[src_ok, "Source"]) | set(df.loc[dst_ok, "Destination"]))
    index = {address: n for n, address in enumerate(addresses)}
    sent = df.loc[src_ok].groupby(["win", "Source"], sort=False).agg(
        rank_mean=("Rank", "mean"), dio_sent=("dio", "sum"), dao_sent=("dao", "sum"),
        dis_sent=("dis", "sum"), packet_sent_count=("Time", "size"),
        interval_mean=("Interval", "mean"), rdao_mean=("RDAO", "mean"),
        rdio_mean=("RDIO", "mean"), sdio_mean=("SDIO", "mean"),
        sdao_mean=("SDAO", "mean"), rank_min=("Rank", "min"), length_mean=("Length", "mean"),
        attack_sent=("attack", "max"))
    sent.index.names = ["win", "address"]
    recv = df.loc[dst_ok].groupby(["win", "Destination"], sort=False).agg(
        packet_received_count=("Time", "size"), attack_recv=("attack", "max"))
    recv.index.names = ["win", "address"]
    nodes = sent.join(recv, how="outer").fillna(0).reset_index()
    nodes["node_id"] = nodes.address.map(index).astype(int)
    nodes["label"] = ((nodes.attack_sent > 0) | (nodes.attack_recv > 0)).astype(int)
    pairs = df.loc[src_ok & dst_ok, ["win", "Source", "Destination"]].drop_duplicates()
    pairs = pairs[pairs.Source != pairs.Destination].copy()
    pairs["source_id"] = pairs.Source.map(index).astype(int)
    pairs["destination_id"] = pairs.Destination.map(index).astype(int)
    return nodes, pairs

