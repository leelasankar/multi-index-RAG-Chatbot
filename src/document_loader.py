"""Document loader for PDF, TXT, and other formats"""

import logging
from pathlib import Path
from typing import List, Tuple
from PyPDF2 import PdfReader
from src.config import DOCUMENTS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Load documents from various formats"""

    @staticmethod
    def load_pdf(file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(file_path, "rb") as file:
                pdf_reader = PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
            return ""

    @staticmethod
    def load_txt(file_path: str) -> str:
        """Load text from TXT file"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except Exception as e:
            logger.error(f"Error reading TXT {file_path}: {e}")
            return ""

    @staticmethod
    def load_markdown(file_path: str) -> str:
        """Load text from Markdown file"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except Exception as e:
            logger.error(f"Error reading MD {file_path}: {e}")
            return ""

    @staticmethod
    def load_all_documents(
        documents_dir: str = str(DOCUMENTS_DIR),
    ) -> List[Tuple[str, str]]:
        """
        Load all documents from directory

        Returns:
            List of tuples (document_name, text_content)
        """
        docs = []
        doc_path = Path(documents_dir)

        if not doc_path.exists():
            logger.warning(f"Documents directory not found: {documents_dir}")
            return docs

        # Load PDF files
        for pdf_file in doc_path.glob("*.pdf"):
            text = DocumentLoader.load_pdf(str(pdf_file))
            if text:
                docs.append((pdf_file.name, text))
                logger.info(f"Loaded PDF: {pdf_file.name}")

        # Load TXT files
        for txt_file in doc_path.glob("*.txt"):
            text = DocumentLoader.load_txt(str(txt_file))
            if text:
                docs.append((txt_file.name, text))
                logger.info(f"Loaded TXT: {txt_file.name}")

        # Load Markdown files
        for md_file in doc_path.glob("*.md"):
            text = DocumentLoader.load_markdown(str(md_file))
            if text:
                docs.append((md_file.name, text))
                logger.info(f"Loaded MD: {md_file.name}")

        logger.info(f"Total documents loaded: {len(docs)}")
        return docs


class TextChunker:
    """Split documents into chunks"""

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ) -> List[str]:
        """
        Split text into chunks with overlap

        Args:
            text: The text to chunk
            chunk_size: Size of each chunk (in characters)
            overlap: Number of overlapping characters

        Returns:
            List of text chunks
        """
        if not text or len(text) == 0:
            return []

        chunks = []
        step = chunk_size - overlap

        for i in range(0, len(text), step):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                chunks.append(chunk)

        return chunks

    @staticmethod
    def create_chunks_with_metadata(
        documents: List[Tuple[str, str]],
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ) -> List[Tuple[str, str, int, str]]:
        """
        Create chunks with metadata

        Returns:
            List of tuples (chunk_text, source_file, chunk_id, full_text)
        """
        chunks_with_meta = []
        chunk_id = 0

        for source_file, text in documents:
            chunks = TextChunker.chunk_text(text, chunk_size, overlap)
            for chunk in chunks:
                chunks_with_meta.append(
                    (chunk, source_file, chunk_id, text)
                )
                chunk_id += 1

        logger.info(f"Created {len(chunks_with_meta)} chunks from documents")
        return chunks_with_meta
