# RAG Unisannio (`rag-unisannio-se`)

Sistema di **Retrieval-Augmented Generation (RAG)** progettato secondo i principi dell'**Ingegneria del Software** e del **Machine Learning Testing** per interrogare in linguaggio naturale i regolamenti didattici dell'Università degli Studi del Sannio.

---

## 1. Obiettivi Architetturali e Qualitativi

* **Manutenibilità & Modularità (OOD):** Decomposizione del flusso monolitico in 6 moduli con responsabilità singola (SRP) e basso accoppiamento tramite *Dependency Injection*.
* **Affidabilità & Anti-Allucinazione (`SelfOracle`):** Supervisione a runtime della confidenza del retrieval tramite soglia di similarità coseno (`0.82`) per bloccare query fuori dominio (*Out-Of-Domain*).
* **Fault Tolerance (SOA QoS):** Degradazione controllata (*graceful degradation*) in caso di timeout o indisponibilità del servizio generativo Ollama.
* **Conformità Legale (OSS License Audit):** Rimozione della libreria copyleft `PyMuPDF` (`AGPL-3.0`) a favore di `pypdf` (`BSD-3-Clause`), rilascio sotto **MIT License** e controllo automatico in CI tramite `pip-licenses`.

---

## 2. Struttura del Repository e Ruolo dei Moduli

```text
rag-unisannio-se/
├── .github/workflows/ci.yml      # Pipeline GitHub Actions (Flake8, Lizard, Pytest, pip-licenses)
├── data/golden_dataset.json      # Dataset di riferimento per test di retrieval e OOD
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configurazione centralizzata immutabile (dataclass frozen)
│   ├── document_processor.py     # Estrazione PDF (pypdf) e segmentazione per articolo
│   ├── embedding_service.py      # Encoding semantico Sentence-BERT (768-dim, L2-normalized)
│   ├── solr_client.py            # Client REST per Apache Solr 9.7 (indicizzazione + kNN search)
│   ├── llm_generator.py          # Client REST per Ollama locale (llama3.2:1b)
│   └── rag_pipeline.py           # Orchestratore RAG, SelfOracle e gestione fallback
├── tests/
│   ├── __init__.py
│   ├── test_unit_and_partition.py # Unit test (Mock/Stub) + Category Partition Testing (14 test)
│   ├── test_ml_metamorphic.py     # Data Quality, Metamorphic Testing, Fairness & SelfOracle (7 test)
│   └── test_deepeval_rag.py       # Valutazione end-to-end LLM-as-a-Judge con DeepEval
├── index_documents.py            # Script CLI di ingestione idempotente da GitHub a Solr
├── cli.py                        # Interfaccia interattiva a riga di comando per gli studenti
├── Dockerfile                    # Immagine container dell'applicazione Python
├── docker-compose.yml            # Orchestrazione multi-container (Solr + Ollama + RAG App)
├── pytest.ini                    # Configurazione marker (slow) e opzioni Pytest
├── requirements.txt              # Dipendenze Python con pinning di sicurezza e licenze permissive
└── LICENSE                       # MIT License + Third-Party Notices (Llama 3.2, Solr, Unisannio)
```

---

## 3. Dettaglio dei Componenti (`src/`)

### 3.1 `src/config.py` — Configurazione Immutabile
* **Classe:** `RAGConfig` (`@dataclass(frozen=True)`)
* **Responsabilità:** Centralizza URL degli endpoint (`solr_base_url`, `ollama_generate_url`), nome del modello di embedding (`nickprock/sentence-bert-base-italian-uncased`), modello LLM (`llama3.2:1b`), parametro `top_k = 3` e la soglia dell'oracolo `similarity_threshold = 0.82`.
* **Proprietà derivate:** Espone `solr_select_url` e `solr_update_url` per evitare duplicazione di stringhe nei client HTTP.

### 3.2 `src/document_processor.py` — Parsing e Chunking Strutturato
* **Struttura dati:** `ArticleChunk` (`doc_id`, `title`, `content`, `embedding_text`, `file_sha`, `source_file`).
* **Classe:** `DocumentProcessor`
  * `normalize_base_id(file_name)`: Converte nomi file eterogenei (es. `Regolamento_didattico-863-CDL_ING_INF_24-25.pdf`) in identificativi puliti.
  * `extract_text_from_pdf_bytes(pdf_bytes)`: Utilizza `pypdf.PdfReader` (`BSD-3-Clause`) per estrarre il testo in memoria senza I/O su disco temporaneo. Solleva `ValueError` su buffer vuoto.
  * `parse_articles(full_text, file_name, file_sha)`: Segmenta il testo tramite regex (`ARTICOLO <N> - <Titolo>`) producendo chunk granulari a livello di singolo articolo e costruendo `embedding_text` (`"<Corso>. <Titolo Semantico>"`) per massimizzare la precisione del retrieval vettoriale.

### 3.3 `src/embedding_service.py` — Servizio di Embedding Semantico
* **Classe:** `EmbeddingService`
* **Responsabilità:** Incapsula il modello `SentenceTransformer` con caricamento *lazy* (`_load_model()`) per velocizzare l'avvio dei test unitari.
* **Metodi:**
  * `encode_documents(texts)` e `encode_query(query)`: Generano vettori `float32` a 768 dimensioni con `normalize_embeddings=True` (rendendo il prodotto scalare equivalente alla similarità coseno).

### 3.4 `src/solr_client.py` — Client di Ricerca Vettoriale
* **Struttura dati:** `RetrievedDocument` (`doc_id`, `title`, `content`, `score`).
* **Classe:** `SolrClient`
  * `is_file_up_to_date(source_file, file_sha)`: Implementa l'**idempotenza** dell'indicizzazione interrogando Solr per `source_file` e `file_sha`, evitando re-indicizzazioni inutili.
  * `index_chunks_batch(chunks, vectors)`: Invia batch JSON con `commit=true` all'endpoint `/update/json/docs`.
  * `search_knn(query_vector, top_k)`: Esegue query Dense Vector kNN (`{!knn f=embedding topK=3}[...]`) e restituisce i documenti ordinati per score decrescente.

### 3.5 `src/llm_generator.py` — Generatore Risposte Locale
* **Classe:** `OllamaGenerator`
* **Responsabilità:** Comunica via REST (`POST /api/generate`) con il runtime locale Ollama (`llama3.2:1b`).
* **Ottimizzazioni:** Imposta `temperature: 0.1` (determinismo), `num_ctx: 2048`, `num_predict: 300` e `keep_alive: "15m"` per mantenere i pesi del modello in RAM tra query consecutive.

### 3.6 `src/rag_pipeline.py` — Orchestratore e SelfOracle
* **Struttura dati:** `RAGResponse` (`question`, `answer`, `sources`, `max_score`, `abstained`, `fallback_triggered`, `latency_seconds`).
* **Classe:** `RAGPipeline`
  * Riceve `config`, `embedder`, `solr` e `generator` nel costruttore (*Dependency Injection*).
  * **Flusso di esecuzione di `ask(question)`:**
    1. Validazione input (solleva `ValueError` su query vuote).
    2. Encoding della query e ricerca kNN su Solr.
    3. **Verifica SelfOracle:** se nessun documento viene trovato o `max_score < 0.82`, imposta `abstained=True` e restituisce un messaggio di astensione senza invocare l'LLM (latenza ~0.09s).
    4. **Generazione con Fault Tolerance:** costruisce il prompt vincolato al contesto e invoca `generator.generate()`. In caso di `requests.RequestException` o `RuntimeError`, attiva `fallback_triggered=True` restituendo l'estratto testuale dell'articolo recuperato.

---

## 4. Strategia di Verifica e Validazione

| Livello di Test | File | Tecnica / Framework | Metriche e Risultati |
|---|---|---|---|
| **Analisi Statica** | `.github/workflows/ci.yml` | `flake8` + `lizard` | 0 errori PEP 8; **AvgCCN = 2.6** (max 9 < soglia 15) |
| **Unit & Black-Box** | `tests/test_unit_and_partition.py` | `pytest` + `unittest.mock` + **Category Partition** (5 frame: `Q1`, `Q2-S1-O1`, `Q2-S1-O2`, `Q2-S2`, `Q3-S1`) | **14/14 PASSED**; **89% Statement Coverage** (**100%** su `rag_pipeline.py` e `llm_generator.py`) |
| **ML Testing** | `tests/test_ml_metamorphic.py` | Data Quality, Golden Dataset `P@1`, Entity Swap (`MR3`), Perturbation (`MR2`), Counterfactual Fairness, OOD SelfOracle | **7/7 PASSED**; verificata invarianza di genere e individuata sensibilità WordPiece ai typo |
| **RAG End-to-End** | `tests/test_deepeval_rag.py` | `DeepEval` + `LocalOllamaJudge` (`llama3.2:1b`) | **Faithfulness = 0.67**, **Answer Relevancy = 0.67** (soglia 0.50) |
| **License Compliance** | `.github/workflows/ci.yml` | `pip-licenses --fail-on="GPL;AGPL..."` | 0 dipendenze copyleft; stack 100% permissivo (`MIT`, `Apache-2.0`, `BSD-3-Clause`) |

---

## 5. Guida Rapida all'Esecuzione

```powershell
# 1. Avvio Apache Solr (in finestra dedicata)
C:\solr-9.7.0\bin\solr.cmd start -f -Dsolr.dns.prevent.reverse.lookup=true

# 2. Avvio Ollama e verifica modello
ollama pull llama3.2:1b

# 3. Indicizzazione regolamenti (242 articoli)
python index_documents.py

# 4. Esecuzione suite di test veloci + coverage
pytest -v -m "not slow" --cov=src --cov-report=term-missing

# 5. Esecuzione valutazione end-to-end DeepEval
pytest tests/test_deepeval_rag.py -v -s

# 6. Avvio CLI interattiva
python cli.py
```

---

## 6. Licenza e Attribuzioni

Questo progetto è distribuito sotto **MIT License** (vedi file `LICENSE`).

* **Built with Meta Llama 3.2** (*Llama 3.2 Community License Agreement*).
* **Apache Solr 9.7** (*Apache License 2.0*).
* **Documentazione accademica:** Regolamenti didattici pubblici dell'Università degli Studi del Sannio.