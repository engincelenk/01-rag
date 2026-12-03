"""Frage an deine Dokumente stellen.

    python ask.py "Wie hoch ist die Kaution?"
"""

import sys

from rag import RAG


def main() -> None:
    if len(sys.argv) < 2:
        print('Benutzung: python ask.py "Deine Frage"')
        sys.exit(1)
    query = " ".join(sys.argv[1:])

    rag = RAG("my_docs/", size=512, k=5)
    print(f"{len(rag.chunks)} Chunks im Index.\n")

    answer, hits = rag.ask(query, cite=True)

    print("Gefundene Stellen (search, k=5):")
    for h in hits:
        print(f"  {h.score:.2f}  {h.chunk.id}")
    print("\nAntwort:\n" + answer)


if __name__ == "__main__":
    main()
