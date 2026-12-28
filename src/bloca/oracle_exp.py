"""Lecture directe de tables simples dans un export Oracle classique (`exp`, ex. VOLVE_PUBLIC.bck), sans Oracle.

Format lu : ... INSERT INTO "T" ("c1", ...) VALUES (...)\n | n colonnes (u16) | (type u16, longueur u16 [, 4 octets si texte])*
| u32 nul | lignes : (longueur u16, octets)* + 0x0000 ; longueur 0xFFFE = NULL ; 0xFFFF = fin de table.
Types geres : texte (1, 96), nombre (2), date (12). Les LOB ne sont pas geres.
"""
from __future__ import annotations

import mmap
import re
import struct
from datetime import datetime

import pandas as pd

_TEXT, _NUMBER, _DATE = (1, 96), 2, 12


def number(b: bytes) -> float:
    """Decode le format NUMBER interne d'Oracle (base 100)."""
    if b == b"\x80":
        return 0.0
    e = b[0]
    if e & 0x80:  # positif
        exp, digits, sign = e - 193, [x - 1 for x in b[1:]], 1
    else:
        body = b[1:-1] if b[-1] == 102 else b[1:]
        exp, digits, sign = 62 - e, [101 - x for x in body], -1
    return sign * float(sum(d * 100.0 ** (exp - i) for i, d in enumerate(digits)))


def _value(raw: bytes, typ: int):
    if typ == _NUMBER:
        return number(raw)
    if typ == _DATE and len(raw) == 7:
        c, y, mo, d, h, mi, s = raw
        try:
            return datetime((c - 100) * 100 + (y - 100), mo, d, h - 1, mi - 1, s - 1)
        except ValueError:
            return None
    return raw.decode("latin1")


def read_table(buf: bytes | mmap.mmap, table: str) -> pd.DataFrame:
    """Toutes les lignes de `table` (plusieurs blocs INSERT possibles)."""
    frames = []
    head = b'INSERT INTO "' + table.encode() + b'" ('
    pos = buf.find(head)
    while pos >= 0:
        eol = buf.find(b"\n", pos)
        stmt = bytes(buf[pos:eol]).decode("latin1")
        cols = re.findall(r'"([^"]+)"', stmt.split("(", 1)[1].split(") VALUES")[0])
        p = eol + 1

        def u16():
            nonlocal p
            v = struct.unpack_from("<H", buf, p)[0]
            p += 2
            return v

        n = u16()
        if n != len(cols):
            raise ValueError(f"{table}: {n} colonnes annoncees, {len(cols)} nommees")
        types = []
        for _ in range(n):
            t, _length = u16(), u16()
            if t in _TEXT:
                p += 4
            elif t not in (_NUMBER, _DATE):
                raise ValueError(f"{table}: type {t} non gere")
            types.append(t)
        if bytes(buf[p:p + 4]) == b"\0\0\0\0":
            p += 4
        else:
            p += 2
        rows = []
        while True:
            first = u16()
            if first == 0xFFFF:
                break
            ln, row = first, []
            for i, t in enumerate(types):
                if i:
                    ln = u16()
                if ln == 0xFFFE:
                    row.append(None)
                else:
                    row.append(_value(bytes(buf[p:p + ln]), t))
                    p += ln
            if u16() != 0:
                raise ValueError(f"{table}: fin de ligne inattendue a l'octet {p}")
            rows.append(row)
        frames.append(pd.DataFrame(rows, columns=cols))
        pos = buf.find(head, p)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
