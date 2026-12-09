from io import BytesIO
import re
from dataclasses import dataclass
from typing import List
from pypdf import PdfReader


@dataclass(frozen=True)
class ArticleChunk:
    doc_id: str
    title: str
    content: str
    embedding_text: str
    file_sha: str
    source_file: str


class DocumentProcessor:
    """Estrae e segmenta in articoli strutturati i regolamenti PDF Unisannio."""

    ARTICLE_PATTERN = re.compile(
        r"(ARTICOLO\s+\d+\s*-\s*[^\n]+)\n(.*?)(?=\nARTICOLO\s+\d+\s*-|\Z)",
        re.DOTALL,
    )

    @staticmethod
    def normalize_base_id(file_name: str) -> str:
        """Normalizza il nome del file PDF in un identificativo leggibile del corso."""
        base = file_name.replace(".pdf", "")
        base = re.sub(r"[_-]?\d{2}[-_]\d{2}$", "", base)
        base = re.sub(r"[_-]+", " ", base).strip()
        return base

    @staticmethod
    def clean_content(raw_text: str) -> str:
        """Rimuove newline ridondanti e spazi multipli preservando la leggibilità."""
        text = re.sub(r"\s+", " ", raw_text).strip()
        return text

    @staticmethod
    def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
        """Estrae il testo concatenato da tutte le pagine di un PDF in memoria."""
        if not pdf_bytes:
            raise ValueError("Il buffer PDF fornito è vuoto.")
        reader = PdfReader(BytesIO(pdf_bytes))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages_text)

    def parse_articles(
        self, full_text: str, file_name: str, file_sha: str
    ) -> List[ArticleChunk]:
        """Segmenta il testo completo in chunk granulari per singolo ARTICOLO."""
        if not full_text or not full_text.strip():
            return []

        base_id = self.normalize_base_id(file_name)
        course_label = re.sub(r"^Regolamento\s*", "", base_id, flags=re.IGNORECASE).strip()
        chunks: List[ArticleChunk] = []

        for match in self.ARTICLE_PATTERN.finditer(full_text):
            raw_title = match.group(1).strip()
            raw_body = match.group(2).strip()

            art_num_match = re.search(r"ARTICOLO\s+(\d+)", raw_title)
            if not art_num_match:
                continue
            art_num = art_num_match.group(1)

            cleaned_title = self.clean_content(raw_title)
            cleaned_body = self.clean_content(raw_body)
            if not cleaned_body:
                continue

            # Rimuove "ARTICOLO X -" per ottenere il titolo semantico puro
            semantic_title = re.sub(
                r"^ARTICOLO\s+\d+\s*-\s*", "", cleaned_title
            ).strip()
            embedding_text = (
                f"{course_label}. {semantic_title}"
                if course_label
                else semantic_title
            )

            doc_id = f"{base_id} {art_num}"
            chunks.append(
                ArticleChunk(
                    doc_id=doc_id,
                    title=cleaned_title,
                    content=cleaned_body,
                    embedding_text=embedding_text,
                    file_sha=file_sha,
                    source_file=file_name,
                )
            )

        return chunks
