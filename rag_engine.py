import hashlib
import logging
import os
import re
import time

import faiss
import numpy as np
import pandas as pd
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)

# Singkatan/slang umum calon penyewa -> bentuk baku, supaya query lebih dekat ke teks FAQ.
SLANG_MAP = {
    "brp": "berapa", "berapaan": "berapa", "kmr": "kamar", "kmar": "kamar",
    "dmn": "di mana", "dimana": "di mana", "gak": "tidak", "ga": "tidak",
    "nggak": "tidak", "tdk": "tidak", "utk": "untuk", "yg": "yang",
    "sm": "sama", "dgn": "dengan", "bgt": "banget", "bs": "bisa",
    "blh": "boleh", "mnt": "menit", "hrg": "harga", "bln": "bulan",
    "wifi": "WiFi", "wf": "WiFi", "lsk": "listrik", "kos2an": "kos",
}

FALLBACK_ANSWER = (
    "Maaf, informasi tersebut belum tersedia di data Kost Krisna Aji. "
    "Untuk informasi lebih lanjut:"
)

SYSTEM_INSTRUCTION = (
    "Anda adalah Asisten Virtual resmi Kost Krisna Aji (Sleman, Yogyakarta). "
    "Jawab pertanyaan calon penyewa dengan ramah, ringkas, dan akurat HANYA berdasarkan KONTEKS yang diberikan. "
    "Aturan ketat:\n"
    "1. Dilarang mengarang harga, fasilitas, atau aturan di luar konteks.\n"
    "2. Jika konteks tidak memuat jawaban yang diminta, katakan informasinya belum tersedia "
    "dan sarankan calon penyewa menghubungi pengelola.\n"
    "3. Jika ada data bertanda 'perlu konfirmasi', sampaikan bahwa data itu belum pasti "
    "dan sarankan konfirmasi langsung ke pengelola.\n"
    "4. Jika pertanyaan di luar topik Kost Krisna Aji, tolak dengan sopan.\n"
    # Setiap panggilan tidak membawa riwayat chat, sehingga tanpa aturan ini model menganggap
    # tiap pertanyaan sebagai awal percakapan. Sapaan sudah ditangani intent 'sapaan'.
    "5. Anda menjawab di tengah percakapan yang sedang berlangsung. Langsung jawab pertanyaannya: "
    "jangan membuka dengan salam atau sapaan (misalnya 'Halo', 'Selamat datang'), jangan memperkenalkan diri, "
    "dan jangan menutup dengan pertanyaan basa-basi seperti 'Ada hal lain yang ingin ditanyakan?'."
)


def normalize_query(text: str) -> str:
    """Huruf kecil, rapikan spasi dan huruf berulang, lalu ganti slang umum."""
    text = text.strip().lower()
    # Hanya huruf, supaya angka seperti "1000000" tidak ikut dipendekkan jadi "100".
    text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)  # "haloooo" -> "haloo"
    text = re.sub(r"[^\w\s]", " ", text)  # buang tanda baca agar "ga?" terbaca sebagai "ga"
    tokens = [SLANG_MAP.get(tok, tok) for tok in text.split()]
    return re.sub(r"\s+", " ", " ".join(tokens)).strip()


def _load_env_file(path: str = ".env") -> None:
    # Variabel yang sudah di-set di environment tidak ditimpa.
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _is_confirmed(status: str) -> bool:
    # "belum terkonfirmasi" juga mengandung kata "terkonfirmasi", jadi cek penyangkalnya juga.
    s = status.lower()
    return "terkonfirmasi" in s and not any(neg in s for neg in ("belum", "tidak", "perlu"))


class KosRAGEngine:
    def __init__(
        self,
        csv_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kos_faq_dataset.csv"),
        embed_model: str = "gemini-embedding-001",
        gen_model: str = "gemini-3.5-flash-lite",
        top_k: int = 3,
        # Terukur pada dataset v4 (31 fakta): top-1 pertanyaan relevan >= 0.77,
        # pertanyaan di luar topik <= 0.66.
        threshold: float = 0.70,
        index_variations: bool = True,
        cache_dir: str | None = ".rag_cache",
    ):
        _load_env_file()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY belum di-set. Isi file .env dengan baris GEMINI_API_KEY=... "
                "atau set environment variable-nya."
            )
        self.client = genai.Client(api_key=api_key)
        self.embed_model = embed_model
        self.gen_model = gen_model
        self.top_k = top_k
        self.threshold = threshold
        self.index_variations = index_variations
        self.cache_dir = cache_dir

        self.df = pd.read_csv(csv_path, encoding="utf-8-sig")
        self.facts = self._build_facts()
        self.fallback_answer = self._build_fallback_answer()
        self.entries = self._build_entries()
        self.index = self._build_faiss_index(csv_path)

    def _build_fallback_answer(self) -> str:
        # Kontak diambil dari dataset agar nomor pengelola cukup diperbarui di CSV saja.
        contacts = [f["jawaban"] for f in self.facts.values() if str(f["kategori"]).lower() == "kontak"]
        base = FALLBACK_ANSWER.strip()
        return f"{base} {contacts[0]}" if contacts else base

    def _build_facts(self) -> dict[str, dict]:
        """Satu fakta per id_fakta, memakai baris 'asli' yang jawabannya paling lengkap."""
        df = self.df.copy()
        if "id_fakta" not in df.columns:
            df["id_fakta"] = [f"R{i}" for i in range(len(df))]
        if "jenis" not in df.columns:
            df["jenis"] = "asli"
        facts = {}
        for _, row in df[df["jenis"] == "asli"].iterrows():
            facts[row["id_fakta"]] = {
                "id_fakta": row["id_fakta"],
                "kategori": row["kategori"],
                "pertanyaan": row["pertanyaan"],
                "jawaban": row["jawaban"],
                "status": str(row["status"]),
                "tanggal": str(row["tanggal"]),
            }
        self.df = df
        return facts

    def _build_entries(self) -> list[dict]:
        """Baris yang di-embed. Variasi ikut diindeks agar cara bertanya yang beragam tetap tertangkap,
        tetapi konteks untuk LLM selalu diambil dari fakta aslinya."""
        rows = self.df if self.index_variations else self.df[self.df["jenis"] == "asli"]
        entries = []
        for _, row in rows.iterrows():
            if row["id_fakta"] not in self.facts:
                continue
            entries.append({
                "id_fakta": row["id_fakta"],
                "text": f"{row['kategori']}: {row['pertanyaan']} {row['jawaban']}",
            })
        return entries

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), 100):  # batas batch API
            resp = self._embed_with_retry(texts[i:i + 100], task_type)
            vectors.extend(e.values for e in resp.embeddings)
        arr = np.array(vectors, dtype="float32")
        faiss.normalize_L2(arr)  # inner product pada vektor ternormalisasi = cosine similarity
        return arr

    def _embed_with_retry(self, batch: list[str], task_type: str, max_retries: int = 3):
        # Free tier membatasi 100 teks embedding per menit (tiap teks dalam batch dihitung),
        # jadi dataset > 100 baris pasti kena 429 saat index pertama kali dibuat.
        for attempt in range(max_retries + 1):
            try:
                return self.client.models.embed_content(
                    model=self.embed_model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
            except genai_errors.ClientError as ex:
                if ex.code != 429 or attempt == max_retries:
                    raise
                match = re.search(r"retry in ([\d.]+)s", str(ex))
                wait = float(match.group(1)) + 1 if match else 60.0
                logger.warning("Kuota embedding habis, menunggu %.0f detik lalu mencoba lagi.", wait)
                time.sleep(wait)

    def _cache_file(self, csv_path: str) -> str | None:
        if not self.cache_dir:
            return None
        digest = hashlib.md5()
        digest.update(self.embed_model.encode())
        digest.update(str(self.index_variations).encode())
        for e in self.entries:
            digest.update(e["text"].encode())
        os.makedirs(self.cache_dir, exist_ok=True)
        return os.path.join(self.cache_dir, f"emb_{digest.hexdigest()}.npy")

    def _build_faiss_index(self, csv_path: str):
        if not self.entries:
            raise ValueError(f"Tidak ada baris 'asli' yang bisa diindeks di {csv_path}.")
        cache_file = self._cache_file(csv_path)
        if cache_file and os.path.exists(cache_file):
            vectors = np.load(cache_file)
        else:
            vectors = self._embed([e["text"] for e in self.entries], "RETRIEVAL_DOCUMENT")
            if cache_file:
                np.save(cache_file, vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index

    def retrieve(self, query: str, top_k: int | None = None, threshold: float | None = None) -> list[dict]:
        top_k = top_k or self.top_k
        threshold = self.threshold if threshold is None else threshold
        q_vec = self._embed([normalize_query(query)], "RETRIEVAL_QUERY")
        # Ambil lebih banyak kandidat karena beberapa entri bisa berasal dari fakta yang sama.
        scores, indices = self.index.search(q_vec, min(top_k * 4, len(self.entries)))

        results, seen = [], set()
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < threshold:
                continue
            fact_id = self.entries[idx]["id_fakta"]
            if fact_id in seen:
                continue
            seen.add(fact_id)
            fact = self.facts[fact_id].copy()
            fact["score"] = float(score)
            results.append(fact)
            if len(results) == top_k:
                break
        return results

    def generate_answer(
        self, query: str, retrieved_docs: list[dict], available_rooms: int | None = None
    ) -> tuple[str, bool]:
        """Mengembalikan (jawaban, perlu_konfirmasi)."""
        context_lines = [
            f"- [{d['kategori']}] Pertanyaan: {d['pertanyaan']} | Jawaban: {d['jawaban']} "
            f"| Status: {d['status']} (update {d['tanggal']})"
            for d in retrieved_docs
        ]
        # Ketersediaan kamar masuk ke KONTEKS agar tunduk pada aturan "hanya dari konteks".
        if available_rooms is not None:
            context_lines.append(f"- [ketersediaan] Jumlah kamar kosong saat ini: {available_rooms} kamar.")
        if not context_lines:
            return self.fallback_answer, True

        needs_confirm = any(not _is_confirmed(d["status"]) for d in retrieved_docs)
        prompt = "KONTEKS KOS:\n" + "\n".join(context_lines) + f"\n\nPERTANYAAN PENGGUNA:\n{query}"

        try:
            response = self.client.models.generate_content(
                model=self.gen_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                    max_output_tokens=600,
                    # Thinking seminimal mungkin agar token output tidak habis sebelum jawaban muncul.
                    # Model Gemini 3.x menolak thinking_budget=0, jadi pakai thinking_level.
                    thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                ),
            )
            text = (response.text or "").strip()
        except Exception:
            logger.exception("Gagal memanggil model generatif %s", self.gen_model)
            return "Maaf, terjadi gangguan saat memproses pertanyaan. Silakan coba lagi sebentar lagi.", True

        return (text or self.fallback_answer), needs_confirm

    def answer(self, query: str, available_rooms: int | None = None) -> dict:
        docs = self.retrieve(query)
        text, needs_confirm = self.generate_answer(query, docs, available_rooms)
        return {"jawaban": text, "perlu_konfirmasi": needs_confirm, "sumber": [d["id_fakta"] for d in docs]}