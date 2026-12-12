"""Manifest loading and corpus ingestion orchestration."""

import json
from pathlib import Path

from app.ingestion.parsers import parse_document
from app.ingestion.schemas import ManifestEntry, ParsedDocument


def load_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Load and validate document entries from data/raw/manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    raw_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_docs = raw_payload["documents"] if isinstance(raw_payload, dict) else raw_payload
    if not isinstance(raw_docs, list):
        raise ValueError("Manifest JSON must contain a list of documents.")

    entries = [ManifestEntry.model_validate(item) for item in raw_docs]
    seen_ids: set[str] = set()
    for entry in entries:
        if entry.doc_id in seen_ids:
            raise ValueError(f"Duplicate doc_id in manifest: {entry.doc_id}")
        seen_ids.add(entry.doc_id)
    return entries


def load_corpus(raw_dir: Path) -> list[ParsedDocument]:
    """Load manifest and parse all referenced PDF, DOCX, and Markdown documents."""
    manifest_entries = load_manifest(raw_dir / "manifest.json")
    return [parse_document(raw_dir, entry) for entry in manifest_entries]
