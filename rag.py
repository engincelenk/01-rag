"""
Mini-RAG zum Lernen – alle Bausteine in einer Datei.

Pipeline (genau wie im Video):
    docs   = load("my_docs/")
    chunks = chunk(docs, size=512)
    vecs   = embed(chunks)
    index  = VectorIndex(vecs)
    hits   = search(query, k=5)
    answer = llm(query, hits, cite=True)
    score  = evaluate(rag, testset)

Jede Funktion ist absichtlich kurz und kommentiert, damit man
Schritt fuer Schritt verstehen kann, was passiert.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. LOAD – Dokumente von der Festplatte lesen
# ---------------------------------------------------------------------------


@dataclass
class Doc:
    source: str  # Dateiname, spaeter fuer die Quellenangabe
    text: str


def load(folder: str = "my_docs/") -> list[Doc]:
    """Liest alle .md- und .txt-Dateien aus einem Ordner."""
    docs = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append(Doc(source=path.name, text=path.read_text(encoding="utf-8")))
    if not docs:
        raise FileNotFoundError(f"Keine .md/.txt-Dateien in {folder} gefunden.")
    return docs


# ---------------------------------------------------------------------------
# 2. CHUNK – Dokumente in kleine Stuecke schneiden
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    id: str  # z. B. "mietvertrag.md#3"
    source: str
    text: str


def chunk(docs: list[Doc], size: int = 512, overlap: int = 64) -> list[Chunk]:
    """
    Schneidet jedes Dokument in Stuecke von hoechstens `size` Zeichen.

    Wir schneiden an Absaetzen (Leerzeilen), damit Saetze nicht mitten
    im Wort zerrissen werden. Ist ein Absatz laenger als `size`, wird er
    hart geteilt. `overlap` Zeichen vom Ende des vorigen Chunks werden
    vorne angehaengt, damit Kontext an der Schnittkante nicht verloren geht.
    """
    chunks: list[Chunk] = []
    for doc in docs:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
        pieces: list[str] = []
        current = ""
        for p in paragraphs:
            # zu lange Absaetze hart teilen
            while len(p) > size:
                pieces.append(p[:size])
                p = p[size:]
            if len(current) + len(p) + 2 <= size:
                current = f"{current}\n\n{p}" if current else p
            else:
                if current:
                    pieces.append(current)
                current = p
        if current:
            pieces.append(current)

        for i, text in enumerate(pieces):
            if i > 0 and overlap > 0:
                text = pieces[i - 1][-overlap:] + " … " + text
            chunks.append(Chunk(id=f"{doc.source}#{i}", source=doc.source, text=text))
    return chunks


# ---------------------------------------------------------------------------
# 3. EMBED – Text in Zahlenvektoren verwandeln
# ---------------------------------------------------------------------------
#
# Ein "Embedding" ist eine Liste von Zahlen, die die Bedeutung eines Textes
# beschreibt. Aehnliche Texte -> aehnliche Vektoren.
#
# Standard hier: TF-IDF. Das ist die einfachste Form und laeuft ohne
# Internet und ohne API-Key. Es versteht keine Synonyme ("Miete" vs.
# "Kaltmiete" klappt, "Wohnung" vs. "Apartment" nicht).
#
# Optional: EMBEDDER=st nutzt ein echtes neuronales Modell
# (sentence-transformers). Das versteht Bedeutung statt nur Woerter.

STOPWORDS = set(
    "der die das und oder ein eine einer eines einem einen ist sind war wird werden "
    "zu im in am an auf aus bei mit von vom zum zur fuer für über ueber nach vor "
    "den dem des es sie er wir ich du ihr man nicht kein keine wie was wer wo "
    "wann welche welcher welches hat haben kann muss soll darf auch noch nur "
    "als so da dass bis um pro je".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zäöüß0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        # Mini-"Stemming": einfache deutsche Endungen abschneiden,
        # damit "Kaution" und "Kautionen" gleich behandelt werden.
        for suffix in ("ungen", "en", "er", "es", "e", "n", "s"):
            if len(w) > 5 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


class TfidfEmbedder:
    """Lernt den Wortschatz aus den Chunks und macht daraus Vektoren."""

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        tokenized = [set(tokenize(t)) for t in texts]
        df = Counter(w for toks in tokenized for w in toks)
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        n = len(texts)
        # seltene Woerter sind wichtiger (IDF = inverse document frequency)
        self.idf = np.array([math.log((1 + n) / (1 + df[w])) + 1 for w in sorted(df)])
        return self

    def __call__(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            for w, count in Counter(tokenize(text)).items():
                if w in self.vocab:
                    vecs[row, self.vocab[w]] = (1 + math.log(count)) * self.idf[self.vocab[w]]
        return normalize(vecs)


class SentenceTransformerEmbedder:
    """Echte neuronale Embeddings (lokal, mehrsprachig). pip install sentence-transformers"""

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        return self

    def __call__(self, texts: list[str]) -> np.ndarray:
        return normalize(np.asarray(self.model.encode(texts), dtype=np.float32))


def normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def make_embedder(chunks: list[Chunk]):
    kind = os.getenv("EMBEDDER", "tfidf")
    embedder = SentenceTransformerEmbedder() if kind == "st" else TfidfEmbedder()
    return embedder.fit([c.text for c in chunks])


def embed(chunks: list[Chunk], embedder) -> np.ndarray:
    return embedder([c.text for c in chunks])


# ---------------------------------------------------------------------------
# 4. INDEX + 5. SEARCH – aehnlichste Chunks zur Frage finden
# ---------------------------------------------------------------------------


@dataclass
class Hit:
    chunk: Chunk
    score: float  # Kosinus-Aehnlichkeit: 1 = identisch, 0 = nichts gemeinsam


class VectorIndex:
    """
    Ein Vektor-Index merkt sich alle Chunk-Vektoren und findet zu einer
    Frage die aehnlichsten. Hier ganz simpel als Matrix im Speicher.
    Profi-Varianten (FAISS, pgvector, Cloudflare Vectorize, Qdrant …)
    machen dasselbe, nur schneller bei Millionen Eintraegen.
    """

    def __init__(self, vecs: np.ndarray, chunks: list[Chunk], embedder):
        self.vecs = vecs
        self.chunks = chunks
        self.embedder = embedder

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder([query])[0]
        scores = self.vecs @ q  # Skalarprodukt normierter Vektoren = Kosinus
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


# ---------------------------------------------------------------------------
# 6. LLM – Antwort mit Quellenangabe erzeugen
# ---------------------------------------------------------------------------

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """Du beantwortest Fragen zu Immobilien-Dokumenten.
Nutze NUR die mitgelieferten Quellen. Steht die Antwort nicht darin,
sage ehrlich: "Dazu steht nichts in den Dokumenten."
Antworte kurz auf Deutsch."""

CITE_PROMPT = """Belege jede Aussage mit der Quelle in eckigen Klammern,
z. B. [mietvertrag.md#2]. Erfinde keine Quellen."""


def build_prompt(query: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"<quelle id=\"{h.chunk.id}\">\n{h.chunk.text}\n</quelle>" for h in hits)
    return f"{context}\n\nFrage: {query}"


def llm(query: str, hits: list[Hit], cite: bool = True) -> str:
    """Schickt Frage + gefundene Chunks an Claude."""
    if not hits:
        return "Dazu steht nichts in den Dokumenten."

    # Ohne API-Key: kein LLM, nur die gefundenen Stellen zeigen.
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        best = hits[0]
        return f"(Offline-Modus, kein LLM) Beste Fundstelle [{best.chunk.id}]:\n{best.chunk.text}"

    import anthropic

    client = anthropic.Anthropic()  # liest ANTHROPIC_API_KEY aus der Umgebung
    system = SYSTEM_PROMPT + ("\n" + CITE_PROMPT if cite else "")
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": build_prompt(query, hits)}],
        output_config={"effort": "low"},  # einfache Q&A -> wenig "Nachdenken", guenstig
        # Falls das Modell eine Anfrage ablehnt, uebernimmt automatisch ein anderes.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return "(Das Modell hat die Anfrage abgelehnt.)"
    return "".join(b.text for b in response.content if b.type == "text").strip()


# ---------------------------------------------------------------------------
# Alles zusammen: die RAG-Klasse
# ---------------------------------------------------------------------------


class RAG:
    def __init__(self, folder: str = "my_docs/", size: int = 512, k: int = 5):
        self.k = k
        docs = load(folder)                                   # 1. laden
        self.chunks = chunk(docs, size=size)                  # 2. schneiden
        self.embedder = make_embedder(self.chunks)
        vecs = embed(self.chunks, self.embedder)              # 3. Vektoren
        self.index = VectorIndex(vecs, self.chunks, self.embedder)  # 4. Index

    def search(self, query: str) -> list[Hit]:               # 5. suchen
        return self.index.search(query, k=self.k)

    def ask(self, query: str, cite: bool = True) -> tuple[str, list[Hit]]:
        hits = self.search(query)
        return llm(query, hits, cite=cite), hits              # 6. antworten


# ---------------------------------------------------------------------------
# 7. EVALUATE – wie gut ist das System wirklich?
# ---------------------------------------------------------------------------


def evaluate(rag: RAG, testset_path: str = "testset.json", with_llm: bool = False) -> dict:
    """
    Misst zwei Dinge:

    - Retrieval (immer): Ist die richtige Datei unter den Top-k Treffern?
      -> "hit_rate". Wenn das schlecht ist, kann auch das beste LLM
         nicht richtig antworten.
    - Antwort (nur mit API-Key und with_llm=True): Enthaelt die Antwort
      die erwarteten Stichworte, und ist eine Quelle zitiert?
    """
    testset = json.loads(Path(testset_path).read_text(encoding="utf-8"))
    rows = []
    for case in testset:
        hits = rag.search(case["question"])
        sources = [h.chunk.source for h in hits]
        row = {
            "question": case["question"],
            "retrieval_ok": case["expected_source"] in sources,
            "rank": sources.index(case["expected_source"]) + 1
            if case["expected_source"] in sources
            else None,
        }
        if with_llm:
            answer = llm(case["question"], hits, cite=True)
            low = answer.lower()
            row["answer"] = answer
            row["keywords_ok"] = all(kw.lower() in low for kw in case["expected_keywords"])
            row["cited"] = bool(re.search(r"\[[^\]]+\.(md|txt)#\d+\]", answer))
        rows.append(row)

    n = len(rows)
    result = {
        "n": n,
        "hit_rate": sum(r["retrieval_ok"] for r in rows) / n,
        # MRR: belohnt, wenn der richtige Treffer weit oben steht
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "rows": rows,
    }
    if with_llm:
        result["answer_accuracy"] = sum(r["keywords_ok"] for r in rows) / n
        result["citation_rate"] = sum(r["cited"] for r in rows) / n
    return result
