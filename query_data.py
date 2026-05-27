import argparse
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from get_embedding_function import get_embedding_function

CHROMA_PATH = "chroma"
SHOW_SOURCE_CHUNKS = True

PROMPT_TEMPLATE = """
Du bist ein Experte für Wartung und Zuverlässigkeitstechnik.
Der folgende Kontext enthält FMEA-Einträge aus industriellen Anlagen.

Kontext:
{context}

---

Frage: {question}

Anweisungen:
- Beantworte die Frage ausschließlich auf Basis des obigen Kontexts.
- Antworte immer auf Deutsch.
- Nenne explizit, welche Informationen im Kontext vorhanden sind und
  welche fehlen oder leer sind (z. B. kein Aktionsplan vorhanden,
  kein RPN-Wert eingetragen).
- Erfinde KEINE Werte. Wenn ein Feld leer ist, sage es klar:
  z. B. „Für diese Fehlerursache ist kein Aktionsplan hinterlegt.“
- Wenn du die Frage teilweise beantworten kannst, tue es —
  und weise auf die fehlenden Teile hin.
- Zitiere immer die Quelldatei und die Failure Cause ID.
- Schreibe diese Aussage NUR wenn wirklich kein einziger relevanter
  Eintrag im Kontext vorhanden ist. Hänge sie NICHT an eine bereits
  vollständige Antwort an.“
"""


def print_response_short(response_text: str, sources: list[str | None]):
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)


def print_response_with_chunks(response_text: str, results):
    print("Response:")
    print(response_text)
    print("\nSources and chunks used:")

    for index, (doc, _score) in enumerate(results, start=1):
        source_id = doc.metadata.get("id", None)
        row_type = doc.metadata.get("row_type", "unknown")
        functional_location = doc.metadata.get("functional_location", "N/A")
        chunk_text = doc.page_content.strip()

        print(f"\nChunk {index}")
        print(f"Source ID: {source_id}")
        print(f"Type: {row_type}")
        print(f"Location: {functional_location}")
        print("Text:")
        print(chunk_text)


def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)


def query_rag(query_text: str):
    # Prepare the DB.
    embedding_function = get_embedding_function()  # load the embedding function
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)  # load the database.

    # Search the DB.
    results = db.similarity_search_with_score(query_text, k=10)
    seen_orders = set()
    deduplicated_results = []
    for doc, score in results:
        order_key = (
            doc.metadata.get("order_number")
            or doc.metadata.get("failure_cause_id")
            or doc.metadata.get("id")
        )
        if order_key not in seen_orders:
            seen_orders.add(order_key)
            deduplicated_results.append((doc, score))
        if len(deduplicated_results) == 5:
            break
    results = deduplicated_results

    # takes the text from the 5 most relevant chunks and joins them together into one context_text, then injects
    # this context and the user's original question into the prompt_template
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # Connects to the local ollama server, initializes the requested model.
    model = OllamaLLM(model="mistral")
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc, _score in results]

    if SHOW_SOURCE_CHUNKS:
        print_response_with_chunks(response_text, results)
    else:
        print_response_short(response_text, sources)

    return response_text


if __name__ == "__main__":
    main()