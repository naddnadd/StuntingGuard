from __future__ import annotations

import math
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_STOP = frozenset("""
yang dan di ke dari untuk pada dengan atau adalah ini itu dalam oleh sebagai juga tidak dapat akan lebih telah
sudah bagi para serta karena agar jika bila saat ketika antara atas bahwa yaitu yakni ada dapat harus hanya
the of and to in is for on with as by an are be or from that this at
""".split())
_RX_TOKEN = re.compile(r"[a-z0-9]+")
VERSI = "1"


def tokenisasi(teks: str) -> list[str]:
    """Unigram + bigram (bigram hanya dari kata non-stopword yang berdampingan)."""
    t = unicodedata.normalize("NFKD", str(teks).lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    kata = [w for w in _RX_TOKEN.findall(t) if len(w) > 1 and not w.isdigit()]
    uni = [w for w in kata if w not in _STOP]
    bi = [f"{a}_{b}" for a, b in zip(uni, uni[1:])]
    return uni + bi


def _tf(tokens: list[str]) -> dict[str, float]:
    return {t: 1.0 + math.log(c) for t, c in Counter(tokens).items()}      # sublinear tf


class TfidfStore:
    def __init__(self, chunks: list[dict], idf: dict[str, float], bobot: dict[str, list[tuple[int, float]]]):
        self.chunks = chunks
        self.idf = idf
        self.bobot = bobot                  
        self.n_term = len(idf)

    @staticmethod
    def _teks(c: dict) -> str:
        return c.get("embed_text") or c.get("text") or ""

    @classmethod
    def _hitung(cls, chunks: list[dict]):
        n = len(chunks)
        tf_chunk = [_tf(tokenisasi(cls._teks(c))) for c in chunks]
        df = Counter(t for tf in tf_chunk for t in tf)
        # istilah yang hanya muncul di satu chunk dibuang untuk bigram (hemat ruang); unigram tetap
        idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items() if d >= 2 or "_" not in t}
        bobot: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, tf in enumerate(tf_chunk):
            w = {t: v * idf[t] for t, v in tf.items() if t in idf}
            norma = math.sqrt(sum(x * x for x in w.values())) or 1.0
            for t, x in w.items():
                bobot[t].append((i, x / norma))
        return idf, dict(bobot)

    @classmethod
    def muat_atau_bangun(cls, path, chunks: list[dict], fingerprint: str, ulang: bool = False) -> "TfidfStore":
        path = Path(path)
        ids = [str(c.get("id", i)) for i, c in enumerate(chunks)]
        if path.exists() and not ulang:
            try:
                s = cls._muat(path, chunks, fingerprint, ids)
                if s is not None:
                    print(f"[tfidf] database dimuat: {path} ({len(chunks)} chunk, {s.n_term} term)")
                    return s
            except sqlite3.Error:
                pass
        idf, bobot = cls._hitung(chunks)
        s = cls(chunks, idf, bobot)
        cls._simpan(path, s, fingerprint, ids)
        print(f"[tfidf] database dibangun: {path} ({len(chunks)} chunk, {s.n_term} term)")
        return s

    @staticmethod
    def _simpan(path: Path, s: "TfidfStore", fingerprint: str, ids: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        con = sqlite3.connect(path)
        con.executescript("""
            CREATE TABLE info(kunci TEXT PRIMARY KEY, nilai TEXT);
            CREATE TABLE chunk(idx INTEGER PRIMARY KEY, chunk_id TEXT);
            CREATE TABLE term(id INTEGER PRIMARY KEY, istilah TEXT UNIQUE, idf REAL);
            CREATE TABLE bobot(term_id INTEGER, idx INTEGER, w REAL);
            CREATE INDEX bobot_term ON bobot(term_id);
        """)
        con.executemany("INSERT INTO info VALUES (?, ?)",
                        [("fingerprint", fingerprint), ("versi", VERSI), ("n_chunk", str(len(ids))), ("n_term", str(s.n_term))])
        con.executemany("INSERT INTO chunk VALUES (?, ?)", list(enumerate(ids)))
        istilah = sorted(s.idf)
        tid = {t: k for k, t in enumerate(istilah)}
        con.executemany("INSERT INTO term VALUES (?, ?, ?)", [(tid[t], t, s.idf[t]) for t in istilah])
        con.executemany("INSERT INTO bobot VALUES (?, ?, ?)",
                        [(tid[t], i, w) for t, lst in s.bobot.items() for i, w in lst])
        con.commit()
        con.close()

    @classmethod
    def _muat(cls, path: Path, chunks: list[dict], fingerprint: str, ids: list[str]):
        con = sqlite3.connect(path)
        try:
            info = dict(con.execute("SELECT kunci, nilai FROM info"))
            if info.get("fingerprint") != fingerprint or info.get("versi") != VERSI:
                return None
            tersimpan = [r[0] for r in con.execute("SELECT chunk_id FROM chunk ORDER BY idx")]
            if tersimpan != ids:
                return None
            nama = {k: (t, v) for k, t, v in con.execute("SELECT id, istilah, idf FROM term")}
            idf = {t: v for t, v in nama.values()}
            bobot: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for k, i, w in con.execute("SELECT term_id, idx, w FROM bobot"):
                bobot[nama[k][0]].append((i, w))
            return cls(chunks, idf, dict(bobot))
        finally:
            con.close()

    # ------------------------------------------------------------------ cari
    def skor(self, query: str) -> np.ndarray:
        """Kemiripan kosinus TF-IDF query terhadap semua chunk (urutan sama dengan self.chunks)."""
        hasil = np.zeros(len(self.chunks))
        q = {t: v * self.idf[t] for t, v in _tf(tokenisasi(query)).items() if t in self.idf}
        norma = math.sqrt(sum(x * x for x in q.values()))
        if not q or norma == 0:
            return hasil
        for t, x in q.items():
            for i, w in self.bobot.get(t, ()):
                hasil[i] += (x / norma) * w
        return hasil

    def cari(self, query: str, k: int = 5, filter: dict | None = None) -> list[tuple[int, float]]:
        s = self.skor(query)
        urut = np.argsort(-s)
        out: list[tuple[int, float]] = []
        for i in urut:
            if s[i] <= 0:
                break
            if filter and any(self.chunks[i].get("meta", {}).get(k_) != v for k_, v in filter.items()):
                continue
            out.append((int(i), float(s[i])))
            if len(out) >= k:
                break
        return out
