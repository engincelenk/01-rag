# 01-rag – Dein erstes eigenes RAG

Lernprojekt 1 von 3 (danach: `02-agents`, `03-router`).

**RAG** heißt *Retrieval-Augmented Generation*: Bevor das Sprachmodell
antwortet, **sucht** das Programm die passenden Stellen in **deinen eigenen
Dokumenten** und gibt sie dem Modell mit. So antwortet die KI über Dinge,
die sie nie gelernt hat (dein Mietvertrag, dein Exposé), und sagt dazu,
**woher** sie es weiß.

Ohne RAG: „Wie hoch ist die Kaution?“ → das Modell rät.
Mit RAG: „Die Kaution beträgt 2.106 Euro [mietvertrag_auszug.md#2].“

---

## Die 7 Zeilen aus dem Video

```python
docs   = load("my_docs/")          # 1. Dokumente laden
chunks = chunk(docs, size=512)     # 2. in Stücke schneiden
vecs   = embed(chunks)             # 3. Stücke in Zahlen verwandeln
index  = VectorIndex(vecs)         # 4. Suchindex bauen
hits   = search(query, k=5)        # 5. die 5 passendsten Stücke finden
answer = llm(query, hits, cite=True)  # 6. LLM antwortet mit Quellen
score  = evaluate(rag, testset)    # 7. messen, wie gut das System ist
```

(Im Video steht `search` vor `VectorIndex`. In echt muss der Index
zuerst gebaut werden, sonst gibt es nichts zu durchsuchen.)

Alles steht in **einer Datei**: [`rag.py`](rag.py). Jeder Schritt ist dort
eine kleine, kommentierte Funktion.

---

## Schnellstart

```bash
# 1. Projekt holen
git clone https://github.com/engincelenk/01-rag.git
cd 01-rag

# 2. Virtuelle Umgebung + Pakete
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. Ohne API-Key ausprobieren (Suche funktioniert schon!)
python evaluate.py
python ask.py "Wie hoch ist die Kaution?"
```

Ohne Key läuft alles im **Offline-Modus**: Die Suche funktioniert, statt
einer KI-Antwort siehst du die beste Fundstelle.

### Mit Claude als LLM

Hol dir einen API-Key unter <https://console.anthropic.com> und setze ihn
**nur im Terminal**, nie in eine Datei im Repo:

```powershell
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```
```bash
# Mac/Linux
export ANTHROPIC_API_KEY="sk-ant-..."
```

Dann:

```bash
python ask.py "Wann war die letzte Mieterhöhung?"
python evaluate.py --llm
```

Jede Frage kostet ein paar Zehntel Cent. `evaluate.py --llm` stellt
12 Fragen.

---

## Die Schritte einzeln erklärt

### 1. `load` – Dokumente laden
Liest alle `.md`- und `.txt`-Dateien aus `my_docs/`. Jedes Dokument merkt
sich seinen Dateinamen, damit wir später die Quelle angeben können.
*Später ausbauen:* PDFs lesen (z. B. mit `pypdf`).

### 2. `chunk` – in Stücke schneiden (size=512)
Ein ganzes Dokument ist zu groß und zu ungenau für die Suche. Wir schneiden
es in Stücke von max. 512 Zeichen, bevorzugt an Absätzen. Jedes Stück
überlappt 64 Zeichen mit dem vorigen, damit an der Schnittkante nichts
verloren geht.
*Experiment:* Ändere `size` auf 200 oder 1000 und schau, wie sich
`evaluate.py` verändert.

### 3. `embed` – Text in Vektoren verwandeln
Ein **Embedding** ist eine lange Liste von Zahlen, die beschreibt, worum
es in einem Text geht. Ähnliche Texte bekommen ähnliche Zahlen.

Standard hier ist **TF-IDF**: zählt Wörter und gewichtet seltene Wörter
stärker. Läuft ohne Internet, ist aber „dumm“: Es versteht keine
Synonyme.
Mit `EMBEDDER=st` (nach `pip install sentence-transformers`) nutzt du ein
echtes neuronales Modell, das Bedeutung versteht.

### 4. `VectorIndex` – Suchindex
Speichert alle Vektoren. Hier einfach als Tabelle im Arbeitsspeicher.
Profi-Datenbanken (FAISS, pgvector, Qdrant, Cloudflare Vectorize) machen
dasselbe, nur schnell bei Millionen Einträgen.

### 5. `search` – die k=5 besten Stücke finden
Die Frage wird genauso in einen Vektor verwandelt. Dann wird verglichen,
welche Chunks am ähnlichsten sind (Kosinus-Ähnlichkeit, 0 bis 1).

### 6. `llm` – Antwort mit Quellenangabe (cite=True)
Frage + die 5 gefundenen Stücke gehen an Claude. Der System-Prompt sagt:
*Nutze nur diese Quellen, nenne sie in eckigen Klammern, und sag ehrlich,
wenn nichts drinsteht.* Das verhindert erfundene Antworten
(„Halluzinationen“).

### 7. `evaluate` – messen statt raten
Das Wichtigste, und das, was die meisten weglassen. `testset.json`
enthält 12 Fragen mit der erwarteten Quelldatei und erwarteten
Stichworten. Gemessen wird:

| Kennzahl | Bedeutung |
|---|---|
| **Hit-Rate @5** | Steckt die richtige Datei unter den 5 Treffern? |
| **MRR** | Wie weit oben? 1,0 = immer Platz 1 |
| **Antwort korrekt** (`--llm`) | Enthält die Antwort die erwarteten Fakten? |
| **Mit Quelle** (`--llm`) | Hat die KI eine Quelle zitiert? |

Aktuelles Ergebnis (TF-IDF, offline):

```
Hit-Rate @5:     92%
MRR:             0.86
```

**Der eine Fehler ist gewollt lehrreich:** Die Frage „Wie lange ist der
Zins *festgeschrieben*?“ findet nichts, weil im Dokument „Sollzins …
*gebunden* für 15 Jahre“ steht. TF-IDF kennt keine Synonyme. Genau
dafür gibt es neuronale Embeddings. Probier es aus:

```bash
pip install sentence-transformers
EMBEDDER=st python evaluate.py        # Windows: $env:EMBEDDER="st"; python evaluate.py
```

So lernst du die wichtigste Regel: **Jede Änderung mit dem Testset
messen.** Nur dann weißt du, ob sie wirklich besser ist.

---

## Beispiel-Dokumente (`my_docs/`)

Alle frei erfunden, passend zu ImmoFuchs:

- `expose_leipzig_gohlis.md` – Exposé einer vermieteten ETW
- `mietvertrag_auszug.md` – Mietvertrag mit Kaution, Mieterhöhung …
- `nebenkostenabrechnung_2025.md` – Betriebskostenabrechnung
- `finanzierungsangebot.md` – Bankangebot mit Zins, Tilgung, Sondertilgung

Leg eigene Dateien dazu (z. B. ein echtes Exposé als `.txt`) und ergänze
passende Fragen in `testset.json`.

---

## Wofür das bei ImmoFuchs gut ist

- **Exposé-Check:** Nutzer lädt ein Exposé hoch, fragt „Wie hoch ist die
  Rücklage?“, die Antwort kommt mit Fundstelle.
- **Mietrecht-Assistent:** Fragen zu Mieterhöhung, Kappungsgrenze,
  Kaution, beantwortet aus geprüften Texten (BGB-Paragrafen, eigene
  Ratgeber) statt aus dem Gedächtnis der KI.
- **Rechner füttern:** Kaltmiete, Kaufpreis, Hausgeld aus dem Exposé
  ziehen und direkt in den Renditerechner übernehmen.

---

## Ideen zum Weiterlernen

1. `size` und `k` variieren und mit `evaluate.py` vergleichen.
2. PDF-Support in `load` einbauen.
3. Neuronale Embeddings (`EMBEDDER=st`) und die Hit-Rate vergleichen.
4. Eigene, schwierige Testfragen schreiben, die das System *nicht* kann.
5. Index auf Festplatte speichern, statt ihn bei jedem Start neu zu bauen.

## Sicherheit

- Der API-Key gehört **nie** ins Repo. `.env` steht in `.gitignore`.
- Das Modell ist per `CLAUDE_MODEL` umstellbar (Standard:
  `claude-opus-5-5`).
