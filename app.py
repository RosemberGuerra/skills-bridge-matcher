import streamlit as st
import google.generativeai as genai
import os

# Configure your Gemini API key from AI Studio
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-1.5-flash")

st.title("Skills Bridge Lab - Recruiter Talent Matcher")

# 1. Upload CV (PDF) directly
uploaded_cv = st.file_uploader("Upload Candidate CV", type=["pdf"])

if uploaded_cv and st.button("Generate Recruiter Brief"):
    with st.spinner("Analyzing candidate against Driessen Groep vacancies..."):
        # Pass the PDF bytes directly to Gemini — no pypdf parsing needed
        cv_part = {
            "mime_type": "application/pdf",
            "data": uploaded_cv.getvalue()
        }
        
        # Read pre-saved vacancies
        with open("vacancies/all_vacancies.txt", "r", encoding="utf-8") as f:
            vacancies_text = f.read()

        prompt = f"""
        You are a talent strategist for Driessen Groep in North Brabant, Netherlands.
        Analyze the attached candidate CV PDF and evaluate them against these vacancies:

        {vacancies_text}

        Generate the 4-part recruiter brief:
        1. Dutch Market Translation & Profile Level (MBO/HBO/WO)
        2. Track Alignment (HR, Digital/Tech, or Process/Business Support)
        3. Vacancy & Traineeship Recommendations (Highlight underutilized skills)
        4. Helmond Lab Observer Guide (Questions & challenge behaviors to observe)
        """

        response = model.generate_content([prompt, cv_part])
        st.markdown(response.text)