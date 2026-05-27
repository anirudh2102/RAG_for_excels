import argparse
import glob
import os
import shutil
from collections import Counter

import pandas as pd
from langchain_core.documents import Document
from get_embedding_function import get_embedding_function
from langchain_chroma import Chroma


CHROMA_PATH = "chroma"
DATA_PATH = "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    args = parser.parse_args()
    if args.reset:
        print("✨ Clearing Database")
        clear_database()

    documents = load_documents()
    chunks = split_documents(documents)
    add_to_chroma(chunks)


def load_documents():
    all_documents = []
    excel_files = glob.glob(os.path.join(DATA_PATH, "*.xlsx"))

    for filepath in excel_files:
        filename = os.path.basename(filepath)

        if filename.startswith("FMEA"):
            docs = load_fmea_file(filepath)
        elif filename.startswith("Shift"):
            docs = load_shift_report_file(filepath)
        else:
            print(f"Skipping unknown file: {filename}")
            continue

        all_documents.extend(docs)
        print(f"Loaded {len(docs)} documents from {filename}")

    print(f"Total documents loaded: {len(all_documents)}")
    type_counts = Counter([d.metadata["row_type"] for d in all_documents])
    print(f"Document type counts: {dict(type_counts)}")
    return all_documents


def _safe_str(value):
    return str(value) if pd.notna(value) else ""


def _find_header_row(header_preview: pd.DataFrame, marker: str):
    for index, row in header_preview.iterrows():
        for value in row.values:
            if pd.isna(value):
                continue
            if str(value).strip() == marker:
                return index
    return None


def _read_excel_with_header_detection(filepath: str, sheet_name: str, marker: str):
    header_preview = pd.read_excel(
        filepath, sheet_name=sheet_name, header=None, nrows=10
    )
    header_row = _find_header_row(header_preview, marker)
    if header_row is None:
        raise ValueError(f"Header row with '{marker}' not found in {filepath}")
    return pd.read_excel(filepath, sheet_name=sheet_name, header=header_row)


def _read_excel_with_header_detection_any_sheet(filepath: str, marker: str):
    with pd.ExcelFile(filepath) as xls:
        for sheet_name in xls.sheet_names:
            header_preview = pd.read_excel(
                filepath, sheet_name=sheet_name, header=None, nrows=10
            )
            header_row = _find_header_row(header_preview, marker)
            if header_row is not None:
                return (
                    pd.read_excel(filepath, sheet_name=sheet_name, header=header_row),
                    sheet_name,
                )

    raise ValueError(
        f"Header row with '{marker}' not found in any sheet of {filepath}"
    )


def load_fmea_file(filepath: str):
    df = _read_excel_with_header_detection(
        filepath, sheet_name="Tabelle1", marker="Failure Cause ID"
    )
    df.columns = [str(c).strip() for c in df.columns]
    df = df.fillna("")
    documents = []

    for _, row in df.iterrows():
        failure_cause_id = str(row.get("Failure Cause ID", "")).strip()
        if not failure_cause_id:
            continue

        content_parts = []
        for col in df.columns:
            if "Unnamed" not in str(col):
                val = str(row[col]).strip()
                if val and val.lower() not in ("nan", "none", ""):
                    content_parts.append(f"{col}: {val}")
        content = "\n".join(content_parts)

        if not content.strip():
            continue

        metadata = {
            "source": filepath,
            "file_name": os.path.basename(filepath),
            "sheet": "Tabelle1",
            "fmea_id": _safe_str(row.get("FMEA ID")),
            "fmea_name": _safe_str(row.get("FMEA")),
            "failure_cause_id": failure_cause_id,
            "functional_location": _safe_str(row.get("Functional Location")),
            "severity": _safe_str(row.get("Severity Max")),
            "occurrence": _safe_str(row.get("Occurrence WO Action Plan")),
            "detection": _safe_str(row.get("Detection WO Action Plan")),
            "rpn": _safe_str(row.get("RPN WO Action Plan")),
            "rcm_strategy": _safe_str(
                row.get("RCM Maintenance Strategy Description")
            ),
            "row_type": "fmea",
        }
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def load_shift_report_file(filepath: str):
    try:
        df = _read_excel_with_header_detection(
            filepath, sheet_name="AllSorted", marker="Technischer Platz"
        )
        sheet_name = "AllSorted"
    except ValueError:
        df, sheet_name = _read_excel_with_header_detection_any_sheet(
            filepath, marker="Technischer Platz"
        )
    documents = []

    for _, row in df.iterrows():
        short_description = _safe_str(row.get("Kurztext Vorgang"))
        full_report = _safe_str(row.get("Beschreibung lang"))
        if not short_description.strip() and not full_report.strip():
            continue

        action_taken = _safe_str(row.get("Rückmeldetext"))

        content = (
            f"Short Description: {short_description}\n"
            f"Action Taken: {action_taken}\n"
            f"Full Report: {full_report}"
        )

        if not content.strip():
            continue

        metadata = {
            "source": filepath,
            "file_name": os.path.basename(filepath),
            "sheet": sheet_name,
            "date": _safe_str(row.get("Start Durchführen")),
            "shift": _safe_str(row.get("Schicht.1")),
            "work_order_type": _safe_str(row.get("Auftragsart")),
            "work_center": _safe_str(row.get("Arbeitsplatz")),
            "functional_location": _safe_str(row.get("Technischer Platz")),
            "order_number": _safe_str(row.get("Auftrag")),
            "source_year": _safe_str(row.get("SourceYear")),
            "row_type": "shift_report",
        }
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def split_documents(documents: list[Document]):
    fmea_docs = []
    shift_docs = []

    for doc in documents:
        if doc.metadata.get("row_type") == "shift_report":
            shift_docs.append(doc)
        else:
            fmea_docs.append(doc)

    if shift_docs:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
        )
        shift_docs = text_splitter.split_documents(shift_docs)

    return fmea_docs + shift_docs


def add_to_chroma(chunks: list[Document]):
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )

    chunks_with_ids = calculate_chunk_ids(chunks)

    existing_items = db.get(include=[])
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"👉 Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        print("✅ Documents added to Chroma")
    else:
        print("✅ No new documents to add")


def calculate_chunk_ids(chunks):
    shift_counters = {}

    for chunk in chunks:
        row_type = chunk.metadata.get("row_type")

        if row_type == "shift_report":
            file_name = chunk.metadata.get("file_name", "")
            functional_location = chunk.metadata.get("functional_location", "")
            order_number = chunk.metadata.get("order_number", "")
            key = (file_name, functional_location, order_number)
            index = shift_counters.get(key, 0)
            chunk_id = (
                f"{file_name}::{functional_location}::{order_number}::{index}"
            )
            shift_counters[key] = index + 1
        else:
            file_name = chunk.metadata.get("file_name", "")
            failure_cause_id = chunk.metadata.get("failure_cause_id", "")
            chunk_id = f"{file_name}::{failure_cause_id}"

        chunk.metadata["id"] = chunk_id

    return chunks


def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)


if __name__ == "__main__":
    main()