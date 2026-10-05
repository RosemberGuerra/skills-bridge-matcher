import time
from google.genai import errors, types

MODELS = ["gemini-3.8-flash", "gemini-2.5-flash"]
MAX_ATTEMPTS = 5


def generate_with_retry(client, prompt: str, system_instruction: str):
    last_err = None
    for model in MODELS:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
            except errors.ServerError as err:  # 5xx: 503, 500, 504...
                last_err = err
                wait = min(2 ** attempt, 60)
                print(f"[{model}] attempt {attempt}/{MAX_ATTEMPTS} failed "
                      f"({err.code}). Retrying in {wait}s...")
                time.sleep(wait)
        print(f"Giving up on {model}, trying next model...")
    raise last_err