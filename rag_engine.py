import os
import re
import time
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_UTAMA = "gemini-3.5-flash-lite"
MODEL_CADANGAN = "gemini-3.5-flash"
DIR_OUTPUT = Path("output_stuntingguard")
DIR_DOCS = Path("docs")
DIR_INDEX = Path(".rag_index")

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
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
            self.matrix = self.vectorizer.fit_transform([c["teks"] for c in chunks])
            with open(self.index_path, "wb") as f:
                pickle.dump((self.chunks, self.vectorizer, self.matrix), f)

    def cari(self, query: str, top_k: int = 5) -> list[dict]:
        if self.vectorizer is None or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = scores.argsort()[::-1][:top_k]
        return [self.chunks[i] for i in top_idx if scores[i] > 0.04]

class StuntingGuardRAG:
    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY belum diatur.")
        self.client = genai.Client(api_key=api_key)
        self.df = pd.read_csv(DIR_OUTPUT / "prioritas_spasial.csv")
        self.doc_index = DocIndex(DIR_DOCS, DIR_INDEX)

    def tanya(self, pertanyaan: str, riwayat_chat: list[dict] = None) -> dict:
        df = self.df
        log_data_dipakai = []
        log_sumber_pdf = []

        def jalankan_query_data(ekspresi_pandas: str) -> str:
            """
            Menjalankan ekspresi Python/Pandas read-only pada DataFrame `df` untuk menjawab pertanyaan analitis,
            sorting (tertinggi/terendah), filtering provinsi/kategori, atau agregasi (mean, count, groupby).
            Kolom tersedia di `df`: peringkat, kabkota, provinsi, skor_prioritas, kategori, pred_stunting,
            faktor_1, rekomendasi, dan indikator wilayah lainnya.
            """
            kata_terlarang = ["import", "open(", "exec", "eval", "os.", "sys.", "subprocess", "__", "to_csv", "drop(", "del "]
            if any(k in ekspresi_pandas for k in kata_terlarang):
                return "Error: Ekspresi tidak diizinkan demi keamanan."
            try:
                hasil = eval(ekspresi_pandas, {"__builtins__": {}}, {"df": df, "pd": pd, "np": np})
                if isinstance(hasil, pd.DataFrame):
                    log_data_dipakai.append(hasil.head(15))
                    return hasil.head(20).to_string(index=False)
                elif isinstance(hasil, pd.Series):
                    df_s = hasil.reset_index()
                    log_data_dipakai.append(df_s.head(15))
                    return hasil.head(20).to_string()
                return str(hasil)
            except Exception as e:
                return f"Error eksekusi pandas: {e}. Kolom tersedia: {list(df.columns)}"

        def cari_dokumen_pedoman(kata_kunci: str) -> str:
            """
            Mencari referensi klinis, tata laksana gizi, standar WHO, atau kebijakan nasional stunting
            dari dokumen PDF resmi (PNPK Stunting, Perpres, Pedoman Kemenkes).
            """
            hasil = self.doc_index.cari(kata_kunci, top_k=5)
            if not hasil:
                return "Tidak ditemukan kutipan yang relevan di dokumen PDF."
            for h in hasil:
                log_sumber_pdf.append(h["sumber"])
            return "\n\n".join([f"[Sumber: {h['sumber']}]\n{h['teks']}" for h in hasil])

        kolom_info = ", ".join(df.columns)
        ringkasan_cepat = (
            f"Total data: {len(df)} Kabupaten/Kota di {df['provinsi'].nunique()} Provinsi. "
            f"Kolom DataFrame `df`: [{kolom_info}]."
        )

        instruksi_sistem = f"""
Anda adalah **StuntingGuard AI**, asisten analisis kebijakan dan kesehatan masyarakat berbasis data dan pedoman resmi.
{ringkasan_cepat}

ATURAN KERJA:
1. SELALU gunakan tool `jalankan_query_data` untuk mengambil fakta angka, peringkat tertinggi/terendah, perbandingan provinsi, atau rata-rata dari DataFrame `df`. Jangan pernah menebak angka!
2. Gunakan tool `cari_dokumen_pedoman` apabila pertanyaan menyangkut intervensi medis, gizi, standar antropometri, regulasi/Perpres, atau tata laksana stunting.
3. Sajikan jawaban dalam bahasa Indonesia yang terstruktur, jelas, dan selalu sertakan catatan kaki singkat bahwa angka skor/prediksi berasal dari data simulasi eksperimen.
"""

        konten_percakapan = []
        if riwayat_chat:
            for msg in riwayat_chat[-6:]:
                role = "user" if msg["role"] == "user" else "model"
                konten_percakapan.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
                )
        konten_percakapan.append(
            types.Content(role="user", parts=[types.Part.from_text(text=pertanyaan)])
        )

        # Coba hingga 3 kali (otomatis pindah ke model cadangan jika server utama padat/503)
        daftar_model = [MODEL_UTAMA, MODEL_CADANGAN, MODEL_UTAMA]
        error_terakhir = None
        resp = None

        for percobaan, nama_model in enumerate(daftar_model):
            try:
                resp = self.client.models.generate_content(
                    model=nama_model,
                    contents=konten_percakapan,
                    config=types.GenerateContentConfig(
                        system_instruction=instruksi_sistem,
                        tools=[jalankan_query_data, cari_dokumen_pedoman],
                        temperature=0.2,
                    ),
                )
                break
            except Exception as e:
                error_terakhir = e
                time.sleep(2 * (percobaan + 1))

        if resp is None:
            return {
                "jawaban": f"⚠️ Server AI Google sedang mengalami kepadatan sementara. Silakan klik ulang pertanyaan Anda dalam beberapa detik. *(Detail teknis: {error_terakhir})*",
                "data_wilayah": pd.DataFrame(),
                "sumber_dokumen": []
            }

        df_gabungan = pd.concat(log_data_dipakai, ignore_index=True) if log_data_dipakai else pd.DataFrame()
        return {
            "jawaban": resp.text,
            "data_wilayah": df_gabungan,
            "sumber_dokumen": list(set(log_sumber_pdf))
        }
