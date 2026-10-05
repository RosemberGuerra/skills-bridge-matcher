import time
from google.genai import errors, types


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