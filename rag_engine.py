import os
import faiss
import numpy as np
import pandas as pd
from google import genai
from google.genai import types

class KosRAGEngine:
    def __init__(self, csv_path: str = "kos_faq_dataset.csv"): #nama file CSV datanya
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.df = pd.read_csv(csv_path)
        self.documents = self._build_documents()
        self.index = self._build_faiss_index()

    def _build_documents(self) -> list[dict]: #fungsi untuk buat dokumen dari data CSV, gabung kategori, pertanyaan, jawaban, status data, tanggal update menjadi string teks. disimpan dalam bentuk dictionary dengan kunci "text", "kategori", dan "status".
        docs = []
        for _, row in self.df.iterrows():
            text = (
                f"Kategori: {row['kategori']} | "
                f"Pertanyaan: {row['pertanyaan']} | "
                f"Jawaban: {row['jawaban']} | "
                f"Status Data: {row['status']} (Update: {row['tanggal']})"
            )
            docs.append({
                "text": text,
                "kategori": row["kategori"],
                "status": row["status"]
            })
        return docs

    def _embed_texts(self, texts: list[str]) -> np.ndarray: #untuk buat embedding vektor dari teks (model embedding Gemini). dinormalisasi pakai L2 normalization untuk pencarian berbasis cosine similarity.
        response = self.client.models.embed_content(
            model="text-embedding-004",
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        )
        vectors = np.array([e.values for e in response.embeddings], dtype="float32")
        faiss.normalize_L2(vectors)
        return vectors

    def _build_faiss_index(self):
        vectors = self._embed_texts([d["text"] for d in self.documents])
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner Product pada vektor ternormalisasi = Cosine Similarity
        index.add(vectors)
        return index

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]: #fungsi untuk melakukan pencarian dokumen relevan berdasarkan query. query diubah menjadi embedding vektor, lalu dicari di index FAISS. hasilnya berupa list dictionary dokumen yang relevan dengan skor similarity > 0.35.
        res = self.client.models.embed_content(
            model="text-embedding-004",
            contents=[query],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        q_vec = np.array([res.embeddings[0].values], dtype="float32")
        faiss.normalize_L2(q_vec)
        scores, indices = self.index.search(q_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and score > 0.35:
                doc = self.documents[idx].copy()
                doc["score"] = float(score)
                results.append(doc)
        return results

    def generate_answer(self, query: str, retrieved_docs: list[dict], available_rooms: int | None = None) -> tuple[str, bool]: #fungsi untuk menghasilkan jawaban dari query berdasarkan dokumen yang relevan. 
        if not retrieved_docs:
            return (
                "Maaf, informasi tersebut belum tersedia di data Kost Krisna Aji. "
                "Silakan hubungi pengelola kos atau ajukan jadwal survei melalui formulir di website.",
                True
            )

        context_str = "\n".join([f"- {d['text']}" for d in retrieved_docs])
        needs_confirm = any("perlu konfirmasi" in d["status"].lower() for d in retrieved_docs)
        room_info = f"Jumlah kamar kosong saat ini di database: {available_rooms} kamar." if available_rooms is not None else ""

        system_instruction = (
            "Anda adalah Asisten Virtual resmi Kost Krisna Aji (Sleman, Yogyakarta). "
            "Jawab pertanyaan calon penyewa dengan ramah, ringkas, dan akurat HANYA berdasarkan KONTEKS yang diberikan. "
            "Aturan ketat:\n"
            "1. Dilarang mengarang harga, fasilitas, atau aturan di luar konteks.\n"
            "2. Jika Status Data pada konteks tertulis 'perlu konfirmasi' atau 'perlu konfirmasi kecepatan' "
            "(misalnya kecepatan WiFi 50 Mbps vs 100 Mbps atau ketersediaan alat masak), sampaikan kedua catatan tersebut secara jujur "
            "dan sarankan calon penyewa mengonfirmasi langsung ke pengelola.\n"
            "3. Jika pertanyaan berada di luar topik Kost Krisna Aji, tolak dengan sopan."
        )

        prompt = f"{room_info}\n\nKONTEKS KOS:\n{context_str}\n\nPERTANYAAN PENGGUNA:\n{query}"

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                max_output_tokens=350
            )
        )
        return response.text.strip(), needs_confirm