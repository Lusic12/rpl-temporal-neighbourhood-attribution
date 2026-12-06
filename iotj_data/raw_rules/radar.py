#!/usr/bin/env python3
"""Recompute RADAR node statistics and radio pairs from source CSV.

The inferred public builder rules are cross-checked against an existing Pool;
files and reports are read/written on the server, not on the client. Packet
labels and onset-based alternatives are reported separately.
"""
import argparse
from collections import Counter
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from iotj_data.pool import Pool, OBSERVED, SELF_LOOP


FEATURES = ['rank_mean_source_packets', 'rank_min_source_packets',
            'version_mean_source_packets', 'dio_count_source_packets',
            'dao_count_source_packets', 'dis_count_source_packets',
            'packet_count_sent', 'packet_count_received']
COLS = ['PHY_LAYER_START_TIME(US)', 'SOURCE_ID', 'DESTINATION_ID', 'TRANSMITTER_ID',
        'RECEIVER_ID', 'RPL_RANK', 'RPL_VERSION', 'CONTROL_PACKET_TYPE/APP_NAME', 'PCKT_LABEL']
EXCLUDE = {'Broadcast-0', 'broadcast-0', '0', 'N/A', 'nan', ''}
EXCLUDE_MALFORMED_ROWS = False
UNKNOWN_ID_MAP = {}  # nonnumeric source identifiers are reported and not mapped


def id_for(series):
    s = series.astype(str).str.strip()
    out = pd.to_numeric(s.str.extract(r'-(\d+)$', expand=False), errors='coerce')
    for name, value in UNKNOWN_ID_MAP.items():
        out = out.mask(s.eq(name), value)
    return out.where(~s.isin(EXCLUDE))


def scenario_meta(file, runid):
    if not file.exists():
        return None
    for line in file.read_text(errors='replace').splitlines():
        m = re.match(r'(\d+):\s*.+?Malicious nodes?:\s*(\d+)(?:\s+and\s+(\d+))?\s*-\s*Attack start time:\s*([\d.]+)', line.strip())
        if m and int(m[1]) == int(runid):
            return {'nodes': [int(v) for v in (m[2], m[3]) if v is not None], 'start': float(m[4]) / 1e6}
    return None


def build(path, chunksize):
    sent_parts, recv_parts = [], []
    nodes, edges, pkt_label_nodes, pkt_label_sources = set(), set(), set(), set()
    bad_nodes = set()
    tsum, count = Counter(), Counter()
    rows = 0
    for c in pd.read_csv(path, usecols=COLS, chunksize=chunksize, low_memory=False):
        rows += len(c)
        if EXCLUDE_MALFORMED_ROWS:
            malformed = pd.Series(False,index=c.index)
            for col in COLS[1:5]:
                tok=c[col].astype(str).str.strip()
                malformed |= ~tok.isin(EXCLUDE) & id_for(c[col]).isna()
            c=c.loc[~malformed].copy()
        t = pd.to_numeric(c[COLS[0]], errors='coerce').fillna(0) / 1e6
        w = (t / 5).astype(np.int64)
        identity = []
        for col in COLS[1:5]:
            s = c[col].astype(str).str.strip()
            ids = id_for(c[col])
            unhandled = ~s.isin(EXCLUDE) & ids.isna()
            bad_nodes.update(s[unhandled].unique().tolist())
            valid = ids.notna()
            nodes.update(zip(w[valid].astype(int), ids[valid].astype(int)))
            identity.append(ids)
        src, dst, tx, rx = identity
        good = src.notna()
        rank = pd.to_numeric(c['RPL_RANK'], errors='coerce').fillna(0)
        version = pd.to_numeric(c['RPL_VERSION'], errors='coerce').fillna(0)
        ctrl = c['CONTROL_PACKET_TYPE/APP_NAME'].astype(str).str.upper()
        src_frame = pd.DataFrame({'win': w[good], 'id': src[good].astype(int),
            'rank': rank[good].where(rank[good] > 0), 'ver': version[good],
            'dio': ctrl[good].str.contains('DIO', regex=False).astype(int),
            'dao': ctrl[good].str.contains('DAO', regex=False).astype(int),
            'dis': ctrl[good].str.contains('DIS', regex=False).astype(int)})
        grouped = src_frame.groupby(['win','id'], sort=False).agg(
            rsum=('rank','sum'), rn=('rank','count'), rmin=('rank','min'),
            vsum=('ver','sum'), dio=('dio','sum'), dao=('dao','sum'),
            dis=('dis','sum'), sent=('ver','size')).reset_index()
        sent_parts.append(grouped)
        valid_dst = dst.notna()
        recv_parts.append(pd.DataFrame({'win':w[valid_dst], 'id':dst[valid_dst].astype(int)}).groupby(['win','id'], sort=False).size().rename('recv').reset_index())
        valid_edge = tx.notna() & rx.notna() & tx.ne(rx)
        pair = pd.DataFrame({'win':w[valid_edge], 'u':tx[valid_edge].astype(int), 'v':rx[valid_edge].astype(int)}).drop_duplicates()
        edges.update(map(tuple, pair.itertuples(index=False, name=None)))
        attack = pd.to_numeric(c['PCKT_LABEL'], errors='coerce').fillna(0).gt(0)
        for ident, dest in [(src,pkt_label_sources),(src,pkt_label_nodes),(dst,pkt_label_nodes)]:
            valid = attack & ident.notna()
            dest.update(zip(w[valid].astype(int), ident[valid].astype(int)))
        times = pd.DataFrame({'win':w,'t':t}).groupby('win')['t'].agg(['sum','size'])
        tsum.update(times['sum'].to_dict()); count.update(times['size'].to_dict())
    sent = pd.concat(sent_parts).groupby(['win','id']).agg(
        rsum=('rsum','sum'), rn=('rn','sum'), rmin=('rmin','min'), vsum=('vsum','sum'),
        dio=('dio','sum'), dao=('dao','sum'), dis=('dis','sum'), sent=('sent','sum'))
    recv = pd.concat(recv_parts).groupby(['win','id'])['recv'].sum()
    sent['rank_mean'] = sent.rsum.div(sent.rn.replace(0,np.nan)).fillna(0)
    sent['rank_min'] = sent.rmin.fillna(0)
    sent['version_mean'] = sent.vsum / sent.sent
    sent['recv'] = recv
    sent = sent.fillna(0)
    return {'rows':rows,'nodes':nodes,'edges':edges,'sent':sent, 'recv':recv,'unknown_tokens':sorted(bad_nodes),
            'packet_any':pkt_label_nodes,'packet_source':pkt_label_sources,
            'mean_times':{int(k):tsum[k]/count[k] for k in count}}

