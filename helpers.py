import os
import glob
import re
import time
from fpdf import FPDF
import time


def sanitize_text(text: str) -> str:
    """Replaces Unicode punctuation (em-dash, curly quotes, bullets) with Latin-1 safe equivalents."""
    replacements = {
        "—": "-",   # Em dash
        "–": "-",   # En dash
        "’": "'",   # Right single quote
        "‘": "'",   # Left single quote
        "“": '"',   # Left double quote
        "”": '"',   # Right double quote
        "•": "-",   # Bullet
        "…": "...", # Ellipsis
        "\u200b": "",  # Zero-width space
        "\xa0": " ",   # Non-breaking space
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)

    # Safety fallback: convert any remaining unprintable characters to Latin-1
    return text.encode("latin-1", "replace").decode("latin-1")


def load_all_vacancies(directory_path: str) -> tuple[str, int]:
    """Reads all .txt files from the directory and combines them into one string."""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        return "", 0

    txt_files = glob.glob(os.path.join(directory_path, "*.txt"))
    combined_texts = []

    for file_path in txt_files:
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            combined_texts.append(f"### VACANCY FILE: {filename}\n{content}")

    return "\n\n---\n\n".join(combined_texts), len(txt_files)


def create_pdf_report(candidate_name: str, markdown_text: str) -> bytes:
    """Converts a clean markdown recruiter brief into a styled PDF in memory."""
    candidate_name = sanitize_text(candidate_name)
    markdown_text = sanitize_text(markdown_text)

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # Effective page width (margins accounted for)
    usable_width = pdf.epw

    # Document title
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(24, 43, 73)
    pdf.multi_cell(usable_width, 10, "Skills Bridge Lab - Recruiter Brief", new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

    # Subtitle
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(
        usable_width, 
        6, 
        f"Candidate: {candidate_name} | Driessen Groep / TIEC / Tilburg University",
        new_x="LMARGIN", 
        new_y="NEXT",
        wrapmode="CHAR"
    )
    pdf.ln(4)

    # Process markdown lines
    for raw_line in markdown_text.split("\n"):
        line = raw_line.strip()
        
        # Skip empty lines or markdown separator rules (---, ***, ===)
        if not line or set(line).issubset({"-", "*", "_", "="}):
            pdf.ln(2)
            continue

        # Always ensure x position starts at left margin
        pdf.set_x(pdf.l_margin)

        if line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(31, 78, 121)
            clean_text = line.replace("## ", "").strip()
            pdf.multi_cell(usable_width, 7, clean_text, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")
            pdf.ln(1)

        elif line.startswith("### "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(40, 40, 40)
            clean_text = line.replace("### ", "").strip()
            pdf.multi_cell(usable_width, 6, clean_text, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

        elif line.startswith("* ") or line.startswith("- "):
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 30, 30)
            clean_text = re.sub(r"\*\*(.*?)\*\*", r"\1", line[2:])
            pdf.multi_cell(usable_width, 5.5, f"-  {clean_text}", new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 30, 30)
            clean_text = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            pdf.multi_cell(usable_width, 5.5, clean_text, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

    return bytes(pdf.output())


def generate_content_with_retry(client, model, contents, config, max_retries=3, initial_delay=2):
    """Retries generation if the API hits a 503 (high demand) or 429 (rate limit)."""
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )
        except Exception as e:
            # Check for 503 (high demand) or 429 (rate limit)
            err_msg = str(e)
            if "503" in err_msg or "429" in err_msg or "UNAVAILABLE" in err_msg:
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    delay *= 2  # Exponential backoff (e.g., 2s, 4s, 8s)
                    continue
            raise e


