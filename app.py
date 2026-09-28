import os
import certifi

# Fix Windows/Anaconda SSL missing certificate path
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


import glob
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Import custom helpers
from helpers import load_all_vacancies, create_pdf_report, generate_content_with_retry

# ---------------------------------------------------------
# Step 1: Configuration & Client Initialization
# ---------------------------------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="Skills Bridge Lab — Talent Matcher",
    page_icon="💼",
    layout="wide"
)

if not api_key:
    st.error("Missing `GEMINI_API_KEY`. Please set it in your `.env` file.")
    st.stop()

# Initialize the Gemini client
client = genai.Client(api_key=api_key)

VACANCIES_DIR = "vacancies"



# ---------------------------------------------------------
# Step 3: UI Header & Vacancy Status
# ---------------------------------------------------------
st.title("Skills Bridge Lab — Contextual Talent Matcher")
st.caption("Decision-support assistant for Driessen Groep, TIEC & Tilburg University")

vacancies_pool, vacancy_count = load_all_vacancies(VACANCIES_DIR)

# Sidebar with vacancy tracking
with st.sidebar:
    st.header("Workspace Status")
    if vacancy_count > 0:
        st.success(f"✓ Loaded {vacancy_count} vacancy files from `/{VACANCIES_DIR}`")
    else:
        st.warning(f"No `.txt` files found in `/{VACANCIES_DIR}` folder.")
    
    st.divider()
    st.markdown("""
    **Tracks Monitored:**
    1. People & HR
    2. Digital & Technology
    3. Project, Process & Business Support
    """)


# ---------------------------------------------------------
# Step 4: Candidate CV Uploader
# ---------------------------------------------------------
uploaded_files = st.file_uploader(
    "Upload Candidate CVs (PDF)",
    type=["pdf"],
    accept_multiple_files=True,
    help="You can upload one or multiple international CVs at the same time."
)

# ---------------------------------------------------------
# Step 5: Core Processing & LLM Inference
# ---------------------------------------------------------
if uploaded_files and st.button("Generate Recruiter Briefs", type="primary"):
    if vacancy_count == 0:
        st.error("Please add at least one `.txt` file to the `vacancies` directory before running.")
        st.stop()

    # System instruction tailored to Skills Bridge Lab philosophy
    system_instruction = """
    You are an expert talent strategist supporting the 'Skills Bridge Lab' in Helmond (Driessen Groep, TIEC, Tilburg University).
    Candidates are international professionals in Brabant whose skills are often underutilized due to unfamiliar job titles, non-Dutch diplomas, or developing language skills.
    
    Your role is NOT to reject or score candidates. Your role is a Contextual Lens:
    1. Translate their international experience into Dutch market equivalents (MBO/HBO/WO depth, direct outcome-focused phrasing).
    2. Map them to Driessen Groep's 3 tracks (People & HR, Digital & Tech, Project/Process Support).
    3. Highlight underutilized strengths.
    4. Provide recruiters with concrete observation points and exploratory questions for practical lab sessions.
    Keep your tone professional, constructive, and grounded strictly in the provided CV facts.
    """

    for uploaded_file in uploaded_files:
        st.divider()
        st.subheader(f"📄 Candidate Report: {uploaded_file.name}")

        with st.spinner(f"Analyzing {uploaded_file.name} against open vacancies..."):
            # Prepare the PDF as a binary part for Gemini
            pdf_bytes = uploaded_file.getvalue()
            pdf_part = types.Part.from_bytes(
                data=pdf_bytes,
                mime_type="application/pdf"
            )

            # Construct the prompt
            analysis_prompt = f"""
            Analyze the attached candidate CV PDF and evaluate them against the pool of open vacancies provided below.

            ### OPEN VACANCIES POOL:
            {vacancies_pool}

            ---

            Please produce a structured Recruiter Brief using the following Markdown sections:

            ## 1. Candidate Snapshot & Market Translation
            * **Dutch Labor Market Headline:** (A 1-sentence title capturing their core capability in Dutch market terminology).
            * **Estimated Dutch Working Profile:** (MBO-4, HBO, or WO equivalent based on practical vs. theoretical depth).
            * **Language & Communication Readiness:** (English fluency and readiness for hybrid Dutch A2-B1 workplace environments).

            ## 2. Track Alignment (Driessen Groep Focus)
            * **Primary Track:** [People & HR | Digital & Technology | Project, Process & Business Support]
            * **Secondary Track (if applicable):** [Track Name]
            * **Transferable Core Strengths:** (3-4 clear capabilities).
            * **Underutilized / Hidden Capabilities:** (Skills, tools, or scale of past responsibilities often overlooked from their foreign title).

            ## 3. Vacancy & Traineeship Recommendations
            *For the top 1-2 most realistic matches from the vacancies pool:*
            * **Role Title:**
              - *Why this matches:*
              - *Unique value of underutilized skills:*
              - *Bridgeable gaps / Onboarding needs:* (e.g., Dutch language transition, specific tooling).

            ## 4. Helmond Lab Observer Guide (Sessions 2 & 3)
            * **What to observe during group challenges:** (2 concrete behavioral signals).
            * **Targeted conversational questions for recruiter:** (2 questions validating underutilized experience).
            """

            # Call Gemini 2.5 Flash
            try:
                # To this:
                response = generate_content_with_retry(
                    client=client,
                    model="gemini-3.8-flash",
                    contents=[pdf_part, analysis_prompt],
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2
                    )
                )

                # Strip the existing .pdf from the original filename
                base_name = os.path.splitext(uploaded_file.name)[0]
                
                # Generate PDF bytes
                pdf_data = create_pdf_report(base_name, response.text)

                # Download real PDF
                st.download_button(
                    label=f"📥 Download Recruiter Brief (PDF)",
                    data=pdf_data,
                    file_name=f"Recruiter_Brief_{base_name}.pdf",
                    mime="application/pdf",
                    key=f"dl_pdf_{base_name}"
                )

            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {str(e)}")