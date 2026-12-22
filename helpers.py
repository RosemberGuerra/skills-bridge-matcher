import os
import io
import re
import json
import zipfile
import time
from fpdf import FPDF
from google.genai import errors, types


def sanitize_text(text: str) -> str:
    """Replaces Unicode punctuation with Latin-1 safe equivalents."""
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "…": "...",
        "\u200b": "",
        "\xa0": " ",
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    return text.encode("latin-1", "replace").decode("latin-1")


def load_taxonomy(json_path: str = "sectors_taxonomy.json") -> str:
    """Loads and formats the static sectors taxonomy as a string."""
    if not os.path.exists(json_path):
        return ""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return json.dumps(data, indent=2, ensure_ascii=False)


def extract_pdfs_from_zip(zip_bytes: bytes) -> list[tuple[str, bytes]]:
    """Extracts all PDF files from an uploaded zip file in-memory."""
    pdf_files = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for file_info in zf.infolist():
            filename = file_info.filename
            # Ignore subfolder markers, hidden macOS files, and non-PDFs
            if not file_info.is_dir() and filename.lower().endswith(".pdf") and not filename.startswith("__MACOSX"):
                data = zf.read(filename)
                clean_name = os.path.basename(filename)
                pdf_files.append((clean_name, data))
    return pdf_files


def generate_content_with_retry(client, model, contents, config, max_retries=3, initial_delay=2):
    """Retries generation on 503 (high demand) or 429 (rate limit)."""
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )
        except Exception as e:
            err_msg = str(e)
            if "503" in err_msg or "429" in err_msg or "UNAVAILABLE" in err_msg:
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    delay *= 2
                    continue
            raise e


class ConsolidatedRecruiterPDF(FPDF):
    """Custom PDF class with standardized page layout and footer."""
    def footer(self):
        self.set_y(-10)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 8, f"Skills Bridge Lab (Helmond) - Page {self.page_no()}", align="C")


def build_consolidated_pdf(candidate_reports: list[dict]) -> bytes:
    """
    Compiles all candidate briefs into a single PDF document,
    allocating one structured page per candidate.
    """
    pdf = ConsolidatedRecruiterPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    usable_width = 190  # 210mm - (10mm left + 10mm right margin)

    for item in candidate_reports:
        candidate_name = sanitize_text(item["name"])
        markdown_text = sanitize_text(item["text"])

        # Add a fresh page for each candidate
        pdf.add_page()
        pdf.set_margins(10, 10, 10)

        # Header Banner
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(24, 43, 73)
        pdf.multi_cell(usable_width, 7, "Skills Bridge Lab - Candidate Competency Brief", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.multi_cell(
            usable_width,
            5,
            f"Candidate: {candidate_name} | Partners: Driessen Groep / TIEC / Tilburg University",
            new_x="LMARGIN",
            new_y="NEXT"
        )
        pdf.ln(2)

        # Render report lines compactly
        for raw_line in markdown_text.split("\n"):
            line = raw_line.strip()
            if not line or set(line).issubset({"-", "*", "_", "="}):
                pdf.ln(1)
                continue

            pdf.set_x(pdf.l_margin)

            if line.startswith("## "):
                pdf.ln(2)
                pdf.set_font("Helvetica", "B", 10)
                pdf.set_text_color(31, 78, 121)
                clean_text = line.replace("## ", "").strip()
                pdf.multi_cell(usable_width, 5.5, clean_text, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")
            elif line.startswith("### "):
                pdf.ln(1)
                pdf.set_font("Helvetica", "B", 9)
                pdf.set_text_color(50, 50, 50)
                clean_text = line.replace("### ", "").strip()
                pdf.multi_cell(usable_width, 4.8, clean_text, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")
            elif line.startswith("* ") or line.startswith("- "):
                pdf.set_font("Helvetica", "", 8.5)
                pdf.set_text_color(30, 30, 30)
                clean_text = re.sub(r"\*\*(.*?)\*\*", r"\1", line[2:])
                pdf.multi_cell(usable_width, 4.2, f"-  {clean_text}", new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")
            else:
                pdf.set_font("Helvetica", "", 8.5)
                pdf.set_text_color(30, 30, 30)
                clean_text = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
                pdf.multi_cell(usable_width, 4.2, clean_text, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

    return bytes(pdf.output())


def generate_with_retry(client, models, contents, system_instruction,
                        max_passes=2, temperature=0.1):
    last_err = None
    dead = set()  # models that are out of daily quota or don't exist

    for pass_no in range(max_passes):
        for model in models:
            if model in dead:
                continue
            for attempt in range(2):
                try:
                    return client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=temperature,
                        ),
                    )
                except errors.ServerError as err:      # 5xx overload
                    last_err = err
                    time.sleep(3 * (attempt + 1))
                except errors.ClientError as err:      # 4xx
                    last_err = err
                    if err.code == 429:
                        if "PerDay" in str(err):       # daily quota gone
                            dead.add(model)
                        print(f"[{model}] rate limited, trying next model")
                        break
                    if err.code == 404:                # bad model name
                        dead.add(model)
                        break
                    raise                              # 400/403: a real bug
        if pass_no < max_passes - 1 and len(dead) < len(models):
            print("All models busy, waiting 60s for the per-minute quota...")
            time.sleep(60)

    raise last_err
