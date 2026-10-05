"""
generate_taxonomy_from_vacancies.py
Reads all actual vacancy .txt files in /vacancies and uses Gemini to synthesize
the benchmark skills, roles, and competencies for the 3 Skills Bridge Lab tracks.
"""

import os
import glob
import json
import certifi
from dotenv import load_dotenv
from google import genai
from google.genai import types

from helper2 import generate_with_retry

# Windows / Anaconda SSL fix
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")

client = genai.Client(api_key=api_key)

VACANCIES_DIR = "vacancies"
OUTPUT_FILE = "sectors_taxonomy.json"


def load_all_vacancies(directory: str) -> tuple[str, int]:
    """Combines all .txt files from the directory into a single corpus."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        return "", 0

    txt_files = glob.glob(os.path.join(directory, "*.txt"))
    combined = []
    for path in txt_files:
        filename = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            combined.append(f"--- START VACANCY: {filename} ---\n{content}\n--- END VACANCY ---")

    return "\n\n".join(combined), len(txt_files)


def build_taxonomy_from_vacancies():
    corpus, count = load_all_vacancies(VACANCIES_DIR)
    if count == 0:
        print(f"Error: No .txt vacancy files found in /{VACANCIES_DIR}. Add files first.")
        return

    print(f"Loaded {count} vacancy files. Synthesizing taxonomy with Gemini...")

    system_instruction = """
    You are an expert workforce taxonomist and labor market analyst in North Brabant, Netherlands.
    You specialize in translating corporate vacancies into competency benchmarks for the Skills Bridge Lab 
    (an initiative by Driessen Groep, TIEC, and Tilburg University).
    """

    prompt = f"""
    Analyze the full corpus of actual company vacancies provided below.
    Map, synthesize, and categorize all requirements strictly into the three official workshop tracks:
    1. people_and_hr ("People & HR")
    2. digital_and_technology ("Digital & Technology")
    3. project_process_and_business_support ("Project, Process & Business Support")

    For EACH of the three tracks, synthesize from the vacancy corpus:
    - name: Official track display name.
    - description: 1-2 sentences summarizing the core focus across the vacancies in this track.
    - common_roles: Representative job titles found or implied in the corpus.
    - benchmark_hard_skills: 6-10 recurring technical tools, systems, platforms, or domain knowledge explicitly or implicitly required in these roles.
    - benchmark_soft_skills: 5-8 recurring operational, interpersonal, and communication skills required.
    - market_level_indicators: Dutch labor market expectations (typical entry/responsibilities for MBO-4, HBO, and WO levels within this track).

    Return ONLY a valid JSON object matching this exact schema:
    {{
      "version": "1.0",
      "lab": "Skills Bridge Lab - Helmond",
      "partners": ["Driessen Groep", "TIEC", "Tilburg University"],
      "sectors": {{
        "people_and_hr": {{ ... }},
        "digital_and_technology": {{ ... }},
        "project_process_and_business_support": {{ ... }}
      }}
    }}

    VACANCY CORPUS:
    {corpus}
    """

    # Enforce strict JSON output from Gemini
    # response = client.models.generate_content(
    #     model="gemini-3.8-flash",
    #     contents=prompt,
    #     config=types.GenerateContentConfig(
    #         system_instruction=system_instruction,
    #         temperature=0.1,  # Low temperature for factual, deterministic clustering
    #         response_mime_type="application/json"
    #     )
    # )
    response = generate_with_retry(
    client=client,
    prompt=prompt,
    system_instruction=system_instruction,
    )
    # Validate and write JSON
    try:
        taxonomy_dict = json.loads(response.text)
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(taxonomy_dict, f, indent=2, ensure_ascii=False)
        print(f"✓ Success! Generated real taxonomy saved to '{OUTPUT_FILE}'.")
    except json.JSONDecodeError as err:
        print(f"Error parsing JSON output: {err}")
        print(response.text)


if __name__ == "__main__":
    build_taxonomy_from_vacancies()