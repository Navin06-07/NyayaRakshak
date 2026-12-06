import argparse
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

load_dotenv()
logger = logging.getLogger(__name__)

BNS_LAW_TYPE = "Bharatiya Nyaya Sanhita (BNS) 2023"
CASE_LAW_TYPE = "Supreme Court Judicial Precedent"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CHUNK_SIZE = 450
DEFAULT_CHUNK_OVERLAP = 60
DEFAULT_EMBED_BATCH_SIZE = 32


def get_embedding_model() -> HuggingFaceEmbedding:
    model_name = os.getenv("LOCAL_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return HuggingFaceEmbedding(
        model_name=model_name,
        max_length=512,
        embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", str(DEFAULT_EMBED_BATCH_SIZE))),
        normalize=True,
    )


def load_preprocessed_bns_nodes(data_dir: Path) -> List[TextNode]:
    chunks_file = data_dir / "bns_chunks_preprocessed.json"
    if not chunks_file.is_file():
        raise FileNotFoundError(f"BNS chunks not found: {chunks_file}. Run preprocess_bns.py first.")

    import json
    with chunks_file.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("BNS JSON must contain a non-empty list.")

    nodes: List[TextNode] = []
    seen_ids = set()
    invalid = 0

    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            invalid += 1
            continue

        number = str(item.get("section_number", "")).strip()
        text = str(item.get("text", "")).strip()
        chunk_id = str(item.get("chunk_id", f"BNS_{number}_{idx}")).strip()
        sub_clause = str(item.get("sub_clause", "full")).strip()
        section_title = str(item.get("section_title", f"Section {number}")).strip()

        if not number or not text:
            invalid += 1
            continue
        if chunk_id in seen_ids:
            chunk_id = f"{chunk_id}_{idx}"
        seen_ids.add(chunk_id)

        nodes.append(TextNode(
            id_=chunk_id,
            text=text,
            metadata={
                "source": "bns_chunks_preprocessed.json",
                "law_type": BNS_LAW_TYPE,
                "document_type": "bns_section",
                "legal_era": "BNS_2023",
                "section_number": number,
                "sub_clause": sub_clause,
                "section_title": section_title,
                "section_hint": f"Section {number}",
                "page": -1,
            },
        ))

    if not nodes:
        raise ValueError("No valid BNS nodes were found.")
    logger.info("BNS loading complete: %d nodes, %d invalid records.", len(nodes), invalid)
    return nodes


def extract_case_pdf_documents(
    data_dir: Path,
    max_case_pdfs: Optional[int] = None,
) -> List[Document]:
    if max_case_pdfs is not None and max_case_pdfs < 0:
        raise ValueError("--cases cannot be negative.")

    excluded_names = {"final_bns.pdf", "bns.pdf", "bns_2023.pdf"}
    case_pdfs = sorted(
        p for p in data_dir.rglob("*.pdf")
        if p.name.casefold() not in excluded_names
    )
    if max_case_pdfs is not None:
        case_pdfs = case_pdfs[:max_case_pdfs]

    logger.info("Found %d judgment PDFs.", len(case_pdfs))
    documents: List[Document] = []
    failed = 0

    for pdf_index, pdf_path in enumerate(case_pdfs, start=1):
        try:
            logger.info("Reading judgment %d/%d: %s", pdf_index, len(case_pdfs), pdf_path.name)
            reader = PdfReader(str(pdf_path))
            extracted_pages = 0

            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if len(text) < 50:
                    continue

                documents.append(Document(
                    text=text,
                    metadata={
                        "source": pdf_path.name,
                        "source_path": str(pdf_path.relative_to(data_dir)),
                        "law_type": CASE_LAW_TYPE,
                        "document_type": "case_judgment",
                        "legal_era": "pre_BNS_IPC_era",
                        "corpus_year": "2016",
                        "statutory_framework": "Historical IPC-era judgment; verify the statute and provision in the judgment text",
                        "section_number": "",
                        "section_hint": "Historical Supreme Court Judgment",
                        "page": page_number,
                    },
                ))
                extracted_pages += 1

            logger.info("%s: extracted %d pages.", pdf_path.name, extracted_pages)
        except Exception:
            failed += 1
            logger.exception("Could not extract PDF: %s", pdf_path)

    logger.info("PDF extraction complete: %d pages, %d failed PDFs.", len(documents), failed)
    return documents


def copy_collection(source, destination, batch_size: int = 500) -> None:
    total = source.count()
    for offset in range(0, total, batch_size):
        batch = source.get(
            limit=batch_size,
            offset=offset,
            include=["embeddings", "documents", "metadatas"],
        )
        ids = batch.get("ids", [])
        if not ids:
            continue
        embeddings = batch.get("embeddings")
        if embeddings is None:
            raise RuntimeError("Source collection did not return embeddings.")
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
        destination.add(
            ids=ids,
            embeddings=embeddings,
            documents=batch["documents"],
            metadatas=batch["metadatas"],
        )
    if destination.count() != total:
        raise RuntimeError("Collection copy verification failed.")


def build_or_load_vector_index(
    data_dir: str = "./Data",
    chroma_path: str = "./chroma_store",
    collection_name: str = "legal_rag_index",
    force_reindex: bool = False,
    max_case_pdfs: Optional[int] = None,
) -> Tuple[VectorStoreIndex, chromadb.Collection, ChromaVectorStore]:
    data_path = Path(data_dir).resolve()
    chroma_dir = Path(chroma_path).resolve()
    chroma_dir.mkdir(parents=True, exist_ok=True)

    embed_model = get_embedding_model()
    Settings.embed_model = embed_model
    client = chromadb.PersistentClient(path=str(chroma_dir))

    try:
        live_collection = client.get_collection(name=collection_name)
    except Exception:
        live_collection = None

    if live_collection is not None and live_collection.count() > 0 and not force_reindex:
        logger.info("Loading existing collection: %s (%d vectors).", collection_name, live_collection.count())
        live_store = ChromaVectorStore(chroma_collection=live_collection)
        index = VectorStoreIndex.from_vector_store(live_store, embed_model=embed_model)
        return index, live_collection, live_store

    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    bns_nodes = load_preprocessed_bns_nodes(data_path)
    case_documents = extract_case_pdf_documents(data_path, max_case_pdfs)

    chunk_size = int(os.getenv("CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE)))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)))
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Invalid CHUNK_SIZE / CHUNK_OVERLAP.")

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    case_nodes = splitter.get_nodes_from_documents(case_documents, show_progress=True) if case_documents else []
    nodes: List[BaseNode] = [*bns_nodes, *case_nodes]
    if not nodes:
        raise RuntimeError("No source nodes were produced.")

    counters = {}
    for node in nodes:
        metadata = node.metadata
        group_key = (
            metadata.get("law_type", ""),
            metadata.get("source", ""),
            metadata.get("section_number", ""),
            metadata.get("page", -1),
        )
        chunk_index = counters.get(group_key, 0)
        counters[group_key] = chunk_index + 1
        metadata["chunk_index"] = chunk_index
        metadata["chunk_start_char"] = int(getattr(node, "start_char_idx", 0) or 0)

    staging_name = f"{collection_name[:45]}_staging"
    backup_name = f"{collection_name[:45]}_backup"
    for temporary_name in (staging_name,):
        try:
            client.delete_collection(name=temporary_name)
        except Exception:
            pass

    staging_collection = client.create_collection(name=staging_name, metadata={"hnsw:space": "cosine"})
    staging_store = ChromaVectorStore(chroma_collection=staging_collection)
    storage_context = StorageContext.from_defaults(vector_store=staging_store)

    try:
        logger.info("Indexing %d chunks (%d BNS + %d case chunks).", len(nodes), len(bns_nodes), len(case_nodes))
        VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model, show_progress=True)
        staged_count = staging_collection.count()
        if staged_count != len(nodes):
            raise RuntimeError(f"Staging verification failed: expected {len(nodes)}, got {staged_count}.")
    except Exception:
        client.delete_collection(name=staging_name)
        logger.exception("Staging index construction failed.")
        raise

    backup_collection = None
    old_collection_existed = live_collection is not None
    replacement_started = False
    promotion_succeeded = False

    try:
        if old_collection_existed:
            try:
                client.delete_collection(name=backup_name)
            except Exception:
                pass
            backup_collection = client.create_collection(name=backup_name, metadata={"hnsw:space": "cosine"})
            copy_collection(live_collection, backup_collection)

        replacement_started = True
        if old_collection_existed:
            client.delete_collection(name=collection_name)

        live_collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        copy_collection(staging_collection, live_collection)
        if live_collection.count() != staged_count:
            raise RuntimeError("Live collection verification failed.")
        promotion_succeeded = True

    except Exception:
        logger.exception("Index promotion failed. Attempting rollback.")
        if replacement_started:
            try:
                try:
                    client.delete_collection(name=collection_name)
                except Exception:
                    pass
                if backup_collection is not None:
                    restored = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
                    copy_collection(backup_collection, restored)
                    live_collection = restored
                    logger.info("Previous live index restored successfully.")
                elif not old_collection_existed:
                    live_collection = None
            except Exception:
                logger.exception("Automatic rollback failed. The backup collection has been retained.")
        raise

    finally:
        try:
            client.delete_collection(name=staging_name)
        except Exception:
            logger.warning("Staging collection cleanup failed.")

    if promotion_succeeded and backup_collection is not None:
        try:
            client.delete_collection(name=backup_name)
        except Exception:
            logger.warning("Backup collection cleanup failed; it remains available.")

    live_collection = client.get_collection(name=collection_name)
    live_store = ChromaVectorStore(chroma_collection=live_collection)
    index = VectorStoreIndex.from_vector_store(live_store, embed_model=embed_model)

    logger.info(
        "INDEXING COMPLETE | Total vectors: %d | BNS nodes: %d | Judgment pages: %d | Judgment chunks: %d | Collection: %s",
        live_collection.count(), len(bns_nodes), len(case_documents), len(case_nodes), collection_name,
    )
    return index, live_collection, live_store


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Nyaya Rakshak Legal RAG Indexer")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the complete vector index.")
    parser.add_argument("--cases", type=int, default=None, help="Maximum number of judgment PDFs to index.")
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    build_or_load_vector_index(
        data_dir=str(base_dir / "Data"),
        chroma_path=os.getenv("CHROMA_PERSIST_DIR", str(base_dir / "chroma_store")),
        collection_name=os.getenv("COLLECTION_NAME", "legal_rag_index"),
        force_reindex=args.reindex,
        max_case_pdfs=args.cases,
    )
