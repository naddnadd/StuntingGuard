import os
import re
import pickle
import pandas as pd
from pathlib import Path
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_ID = "gemini-3.5-flash-lite"
DIR_OUTPUT = Path("output_stuntingguard")
DIR_DOCS = Path("docs")
DIR_INDEX = Path(".rag_index")

class StructuredStore:
    def __init__(self, csv_path: Path):
        self.df = pd.read_csv(csv_path)
        self.df["_key"] = self.df["kabkota"].astype(str).str.lower().str.strip()

    def cari_wilayah(self, teks: str, top_k: int = 5) -> pd.DataFrame:
        q = teks.lower()
        cocok = self.df[self.df["_key"].apply(
            lambda k: k in q or any(w in q for w in k.split() if len(w) > 4)
        )]
        if not cocok.empty:
            return cocok.sort_values("peringkat").head(top_k)
        return self.df.sort_values("peringkat").head(top_k)

    def ringkasan_nasional(self) -> str:
        total = len(self.df)
        kritis = (self.df["kategori"] == "Prioritas Kritis").sum()
        tinggi = (self.df["kategori"] == "Prioritas Tinggi").sum()
        top5 = self.df.sort_values("peringkat").head(5)[
            ["peringkat", "kabkota", "provinsi", "skor_prioritas", "pred_stunting"]
        ]
        return (
            f"Total wilayah: {total} Kab/Kota | Prioritas Kritis: {kritis} | Prioritas Tinggi: {tinggi}\n"
            f"5 Wilayah Prioritas Tertinggi:\n{top5.to_string(index=False)}"
        )

class DocIndex:
    def __init__(self, docs_dir: Path, index_dir: Path):
        self.docs_dir = docs_dir
        self.index_path = index_dir / "tfidf_docs.pkl"
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunks = []
        self.vectorizer = None
        self.matrix = None
        if self.index_path.exists():
            with open(self.index_path, "rb") as f:
                self.chunks, self.vectorizer, self.matrix = pickle.load(f)
        else:
            self._bangun()

    def _ekstrak_teks(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            import fitz
            with fitz.open(path) as doc:
                return "\n".join(page.get_text() for page in doc)
        return path.read_text(encoding="utf-8", errors="ignore")

    def _bangun(self):
        chunks = []
        if self.docs_dir.exists():
            for p in self.docs_dir.rglob("*"):
                if p.suffix.lower() in {".pdf", ".txt", ".md"}:
                    teks = self._ekstrak_teks(p)
                    paragraf = [b.strip() for b in re.split(r"\n\s*\n", teks) if len(b.strip()) > 60]
                    for i, b in enumerate(paragraf):
                        chunks.append({"id": f"{p.name}#p{i}", "sumber": p.name, "teks": b})
        if chunks:
            self.chunks = chunks
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000)
            self.matrix = self.vectorizer.fit_transform([c["teks"] for c in chunks])
            with open(self.index_path, "wb") as f:
                pickle.dump((self.chunks, self.vectorizer, self.matrix), f)

    def cari(self, query: str, top_k: int = 4) -> list[dict]:
        if self.vectorizer is None or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = scores.argsort()[::-1][:top_k]
        return [self.chunks[i] for i in top_idx if scores[i] > 0.05]

class StuntingGuardRAG:
    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY belum diatur di terminal.")
        self.client = genai.Client(api_key=api_key)
        self.structured = StructuredStore(DIR_OUTPUT / "prioritas_spasial.csv")
        self.doc_index = DocIndex(DIR_DOCS, DIR_INDEX)

    def tanya(self, pertanyaan: str) -> dict:
        df_relevan = self.structured.cari_wilayah(pertanyaan, top_k=5)
        ringkasan_nas = self.structured.ringkasan_nasional()
        konteks_tabel = df_relevan.drop(columns=["_key"], errors="ignore").to_string(index=False)

        dokumen_relevan = self.doc_index.cari(pertanyaan, top_k=4)
        konteks_dok = "\n\n".join(
            [f"[Sumber: {d['sumber']}]\n{d['teks']}" for d in dokumen_relevan]
        ) if dokumen_relevan else "Tidak ada dokumen pedoman eksternal yang cocok."

        prompt_sistem = (
            "Anda adalah asisten analisis kebijakan pencegahan stunting (StuntingGuard). "
            "Jawab pertanyaan secara objektif, ringkas, dan berbasis bukti dari konteks yang diberikan. "
            "Sertakan catatan bahwa angka prediksi berasal dari data simulasi eksperimen jika menyebut skor atau prevalensi."
        )

        prompt_user = f"""
PERTANYAAN PENGGUNA:
{pertanyaan}

KONTEKS 1 — RINGKASAN NASIONAL:
{ringkasan_nas}

KONTEKS 2 — DATA WILAYAH RELEVAN (HASIL MODEL & AHP):
{konteks_tabel}

KONTEKS 3 — KUTIPAN DOKUMEN PEDOMAN:
{konteks_dok}

Berikan jawaban terstruktur yang langsung menjawab pertanyaan pengguna berdasarkan konteks di atas.
"""
        resp = self.client.models.generate_content(
            model=MODEL_ID,
            contents=prompt_user,
            config=types.GenerateContentConfig(
                system_instruction=prompt_sistem,
                temperature=0.2,
            ),
        )
        return {
            "jawaban": resp.text,
            "data_wilayah": df_relevan.drop(columns=["_key"], errors="ignore"),
            "sumber_dokumen": [d["sumber"] for d in dokumen_relevan]
        }
