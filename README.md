# Skills Bridge Matcher — Batch Candidate & Taxonomy Profiler

An end-to-end GenAI decision-support prototype built with **Python**, **Streamlit**, and the **Google Gemini API**. The application ingests batches of unstructured candidate PDF resumes (via `.zip` or multi-file upload), evaluates explicit and inferred competencies against a structured JSON sector taxonomy, and generates a consolidated, human-in-the-loop advisory PDF report.

## Why This Architecture Matters
Operational teams (in HR, insurance claims, or underwriting) frequently receive unstructured PDF documents that must be assessed against standardized business rules. Rather than acting as an opaque automated filter, this tool extracts structured evidence, flags bridgeable gaps, and generates targeted verification questions for human specialists.

## Key Engineering Features
* **Native Multimodal PDF Ingestion:** Passes raw PDF bytes directly to Gemini (`google-genai`), avoiding brittle text-extraction pipelines.
* **Taxonomy Grounding & Schema Enforcement:** Anchors LLM reasoning to a predefined JSON competency framework (`sectors_taxonomy.json`) and enforces a consistent Markdown output structure.
* **Privacy-by-Design Guardrails:** Explicit prompt constraints suppress personal identifiable information (PII) and demographic inference, keeping evaluations strictly competency-based.
* **Cost & Reliability Controls:** Implements SHA-256 content-addressed caching (`.cv_cache/`), multi-model fallback cascades, and rate-limit pacing for reliable batch processing.
* **Automated Reporting:** Compiles individual 1-page candidate briefs into a single downloadable PDF (`fpdf2`) alongside an interactive Streamlit review interface.

## Architecture Flow
```text
[Batch PDF / ZIP Upload]
        │
        ▼
[Natural Sorting & SHA-256 Cache Check]
        │ (cache miss)
        ▼
[Multimodal LLM Inference + JSON Taxonomy Grounding + PII Guardrails]
        │
        ▼
[Structured Markdown Briefs] ──► [Interactive Streamlit UI]
        │
        ▼
[Consolidated Multi-Page PDF Report]
```
## Quickstart
1. Clone the repository and install dependencies:

```Bash
git clone [https://github.com/](https://github.com/)<your-username>/skills-bridge-matcher.git
cd skills-bridge-matcher
uv sync  # or: pip install -r requirements.txt
```
2. Configure your API key:

```Bash
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```
3. Run the application:

```Bash
streamlit run app.py
```