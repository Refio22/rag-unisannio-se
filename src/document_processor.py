import re
from dataclasses import dataclass
from typing import List
import pymupdf as fitz


@dataclass
class ArticleChunk:
    doc_id: str
    title: str
    content: str
    embedding_text: str
    file_sha: str
    source_file: str


class DocumentProcessor:
    """
    Estrae il testo dai regolamenti PDF, li segmenta in articoli
    e prepara i campi strutturati per l'indicizzazione su Solr.
    """

    ARTICLE_SPLIT_PATTERN = re.compile(r"(?=\b(?:ARTICOLO|Articolo|Art\.)\s+\d+)")
    TITLE_INLINE_PATTERN = re.compile(
        r"^(?:ARTICOLO|Articolo|Art\.)\s*(\d+)\s*[-–:.]?\s*(.+?)(?:\n|$)"
    )

    @staticmethod
    def normalize_base_id(pdf_filename: str) -> str:
        base_id = pdf_filename.rsplit(".", 1)[0]
        base_id = re.sub(r"[_\-.]", " ", base_id)
        base_id = re.sub(r"\b24\s*25\b", "", base_id)
        base_id = re.sub(r"\s+", " ", base_id).strip()
        return base_id

    @staticmethod
    def clean_content(raw_text: str) -> str:
        text = raw_text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def extract_text_from_pdf_bytes(self, pdf_bytes: bytes) -> str:
        if not pdf_bytes:
            raise ValueError("Il contenuto del PDF è vuoto.")
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            pages_text = [page.get_text("text") for page in pdf]
        return "\n".join(pages_text)

    def parse_articles(
        self, raw_text: str, pdf_filename: str, file_sha: str
    ) -> List[ArticleChunk]:
        if not raw_text or not raw_text.strip():
            return []

        base_id = self.normalize_base_id(pdf_filename)
        embedding_id = re.sub(r"^\s*Regolamento\s+", "", base_id, flags=re.IGNORECASE).strip()

        raw_sections = self.ARTICLE_SPLIT_PATTERN.split(raw_text)
        chunks: List[ArticleChunk] = []

        for idx, section in enumerate(raw_sections, start=1):
            section = section.strip()
            if not re.match(r"^(?:ARTICOLO|Articolo|Art\.)\s+\d+", section):
                continue

            match = self.TITLE_INLINE_PATTERN.match(section)
            if match:
                art_num = match.group(1)
                art_subtitle = match.group(2).strip()
                title = f"ARTICOLO {art_num} - {art_subtitle}" if art_subtitle else f"ARTICOLO {art_num}"
                body = section[len(match.group(0)):].strip()
            else:
                art_num = str(idx)
                art_subtitle = ""
                title = f"ARTICOLO {art_num}"
                body = section

            cleaned_body = self.clean_content(body)
            if not cleaned_body:
                continue

            doc_id = f"{base_id} {art_num}".strip()
            embedding_title = art_subtitle if art_subtitle else title
            embedding_text = f"{embedding_id}. {embedding_title}"

            chunks.append(
                ArticleChunk(
                    doc_id=doc_id,
                    title=title,
                    content=cleaned_body,
                    embedding_text=embedding_text,
                    file_sha=file_sha,
                    source_file=pdf_filename,
                )
            )

        return chunks
