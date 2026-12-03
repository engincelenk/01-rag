"""Das RAG-System mit dem Testset messen.

    python evaluate.py          # nur Suche messen (kostenlos, offline)
    python evaluate.py --llm    # zusaetzlich Antworten von Claude pruefen
"""

import sys

from rag import RAG, evaluate


def main() -> None:
    with_llm = "--llm" in sys.argv
    rag = RAG("my_docs/", size=512, k=5)
    result = evaluate(rag, "testset.json", with_llm=with_llm)

    for r in result["rows"]:
        mark = "OK " if r["retrieval_ok"] else "XX "
        rank = f"Platz {r['rank']}" if r["rank"] else "nicht gefunden"
        line = f"{mark} {rank:15} {r['question']}"
        if with_llm:
            line += f"  | Stichworte {'ok' if r['keywords_ok'] else 'FEHLT'}, Quelle {'ja' if r['cited'] else 'nein'}"
        print(line)

    print(f"\nFragen:          {result['n']}")
    print(f"Hit-Rate @5:     {result['hit_rate']:.0%}   (richtige Datei unter den Top 5)")
    print(f"MRR:             {result['mrr']:.2f}   (1.0 = immer auf Platz 1)")
    if with_llm:
        print(f"Antwort korrekt: {result['answer_accuracy']:.0%}")
        print(f"Mit Quelle:      {result['citation_rate']:.0%}")


if __name__ == "__main__":
    main()
