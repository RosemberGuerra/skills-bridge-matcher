import hashlib, pathlib, time

CACHE_DIR = pathlib.Path(".cv_cache")
CACHE_DIR.mkdir(exist_ok=True)
DELAY_BETWEEN_CVS = 7  # seconds; raise it if you still get 429s

import os
import certifi

# Windows / Anaconda SSL fix
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from helpers import (
    load_taxonomy,
    extract_pdfs_from_zip,
    generate_content_with_retry,
    build_consolidated_pdf
)
from helper2 import generate_with_retry
# ---------------------------------------------------------
# Step 1: Initialization & Taxonomy Loading
# ---------------------------------------------------------
MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",  # last resort, lower quality
]

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="Skills Bridge Lab - Batch Candidate Profiler",
    page_icon="📋",
    layout="wide"
)

if not api_key:
    st.error("Missing `GEMINI_API_KEY` in `.env`.")
    st.stop()

client = genai.Client(api_key=api_key)
taxonomy_str = load_taxonomy("sectors_taxonomy.json")

# Initialize Session State
if "candidate_results" not in st.session_state:
    st.session_state.candidate_results = []
if "consolidated_pdf_bytes" not in st.session_state:
    st.session_state.consolidated_pdf_bytes = None

# Sidebar Overview
with st.sidebar:
    st.header("Workshop Reference")
    if taxonomy_str:
        st.success("✓ `sectors_taxonomy.json` loaded")
    else:
        st.error("Missing `sectors_taxonomy.json`. Run `generate_taxonomy.py` first.")
    
    st.divider()
    st.markdown("""
    **Core Evaluation Tracks:**
    1. People & HR
    2. Digital & Technology
    3. Project, Process & Business Support
    """)

st.title("Skills Bridge Lab - Candidate Skills & Sector Profiler")
st.caption("Batch intake tool for Driessen Groep, TIEC & Tilburg University")

# ---------------------------------------------------------
# Step 2: Upload Zone (.ZIP or Multiple PDFs)
# ---------------------------------------------------------
upload_choice = st.radio("Choose upload format:", ["ZIP file (Folder of CVs)", "Select Multiple PDFs"], horizontal=True)

raw_cv_files = []  # List of tuples: (filename, bytes)

if upload_choice == "ZIP file (Folder of CVs)":
    uploaded_zip = st.file_uploader("Upload a .zip file containing candidate CVs", type=["zip"])
    if uploaded_zip:
        raw_cv_files = extract_pdfs_from_zip(uploaded_zip.getvalue())
        st.info(f"Extracted {len(raw_cv_files)} PDF CVs from `{uploaded_zip.name}`")
else:
    uploaded_pdfs = st.file_uploader("Upload multiple PDF CVs", type=["pdf"], accept_multiple_files=True)
    if uploaded_pdfs:
        raw_cv_files = [(f.name, f.getvalue()) for f in uploaded_pdfs]

process_btn = st.button("Process All Candidates & Generate Consolidated PDF", type="primary")

# ---------------------------------------------------------
# Step 3: LLM Inference Pipeline
# ---------------------------------------------------------
if process_btn and raw_cv_files:
    if not taxonomy_str:
        st.error("Cannot proceed without `sectors_taxonomy.json`.")
        st.stop()

    system_instruction = """
    You are an expert workforce taxonomist and career strategist supporting the Skills Bridge Lab in Helmond 
    (an initiative by Driessen Groep, TIEC, and Tilburg University).
    Your task is to analyze an international candidate's CV and produce an objective, concise 1-page competency profile 
    grounded strictly in the provided 3-sector taxonomy.
    """

    st.session_state.candidate_results = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, (filename, file_bytes) in enumerate(raw_cv_files):
        status_text.text(f"Analyzing {idx + 1}/{len(raw_cv_files)}: {filename}...")
        
        pdf_part = types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")
        
        prompt = f"""
        Analyze this candidate's CV against the Skills Bridge Lab 3-sector taxonomy provided below.
        
        ### SECTOR TAXONOMY REFERENCE:
        {taxonomy_str}

        ---

        Output a concise, 1-page recruiter summary strictly following this Markdown schema:

        ## 1. Candidate Snapshot
        * **Dutch Working Profile:** [MBO-4 | HBO | WO equivalent level with 1-sentence Dutch market translation]
        * **Language Readiness:** [English level; Dutch A2-B1 readiness indicator]

        ## 2. Sector Alignment (Driessen Groep Tracks)
        * **Primary Match:** [People & HR | Digital & Technology | Project, Process & Business Support]
        * **Secondary Match (if any):** [Track Name]
        * **Alignment Rationale:** (2 sentences explaining why their past experience naturally funnels here)

        ## 3. Skills Matrix (Explicit vs. Inferred)
        * **Hard Skills (Explicit from CV):** [List 3-5 confirmed tools, technical workflows, or methodologies]
        * **Hard Skills (Inferred / Latent):** [List 2-3 unstated skills they must possess given their stated project scope]
        * **Soft Skills (Explicit from CV):** [List 2-3 stated interpersonal/operational traits]
        * **Soft Skills (Inferred / Latent):** [List 2-3 traits implied by cross-functional or international career history]

        ## 4. Taxonomy Fit & Growth Areas
        * **Confirmed Benchmark Skills:** [Matched items directly present in the chosen sector's benchmark list]
        * **Bridgeable Gaps / Workshop Focus:** [1-2 high-value skills or Dutch onboarding aspects to explore in Session 1]
        
        ## 5. Coach Verification Questions
        Write a maximum of 4 questions in total, each one sentence, that a career coach could ask this candidate in Session 1:
        * **Verify inferred skills (2 questions):** [Each question checks one of the inferred/latent hard or soft skills from section 3. Start with the skill in brackets, e.g. "[Stakeholder management]", then ask for a concrete example, such as "Tell me about a time when..."]
        * **Verify bridgeable gaps (2 questions):** [Each question checks one gap from section 4, such as current level, past exposure or willingness to learn. Start with the gap in brackets.]

        Question rules: base each question on this candidate's actual CV, not generic interview questions. Ask open, experience-based questions. Do not ask about skills the CV already states explicitly. Do not ask about age, family situation, nationality, religion, health or residence/visa status.
        """

        try:
            key = hashlib.sha256(file_bytes).hexdigest()
            cache_file = CACHE_DIR / f"{key}.md"

            if cache_file.exists():                      # already done, costs nothing
                text = cache_file.read_text(encoding="utf-8")
            else:
                response = generate_with_retry(
                    client=client,
                    models=MODELS,
                    contents=[pdf_part, prompt],         # CV is now actually sent
                    system_instruction=system_instruction,
                )
                text = response.text
                cache_file.write_text(text, encoding="utf-8")
                time.sleep(DELAY_BETWEEN_CVS)            # pace the requests

            st.session_state.candidate_results.append({
                "name": os.path.splitext(filename)[0],
                "filename": filename,
                "text": text,
            })
        except Exception as e:
            st.error(f"Error analyzing {filename}: {e}")

        progress_bar.progress((idx + 1) / len(raw_cv_files))

    status_text.text("Building consolidated multi-page PDF...")
    st.session_state.consolidated_pdf_bytes = build_consolidated_pdf(st.session_state.candidate_results)
    status_text.success("✓ Batch processing complete!")

# ---------------------------------------------------------
# Step 4: Render UI & Consolidated Download
# ---------------------------------------------------------
if st.session_state.candidate_results and st.session_state.consolidated_pdf_bytes:
    st.divider()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader(f"Processed Candidates ({len(st.session_state.candidate_results)})")
    with col2:
        st.download_button(
            label="📥 Download Consolidated PDF (1 Page Per Candidate)",
            data=st.session_state.consolidated_pdf_bytes,
            file_name="Skills_Bridge_Lab_All_Candidates_Brief.pdf",
            mime="application/pdf",
            type="primary"
        )

    # Display on-screen expandable cards
    for item in st.session_state.candidate_results:
        with st.expander(f"Candidate: {item['name']} ({item['filename']})", expanded=False):
            st.markdown(item["text"])