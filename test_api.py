from google import genai
import os
import time

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

prompt = "What is 2+2? Answer in one word."
model = "gemini-3.5-flash"
n_tests = 8
successes = 0
failures = 0

print(f"Testing {model} with {n_tests} simple calls...")
print("=" * 50)

for i in range(n_tests):
    try:
        r = client.models.generate_content(model=model, contents=prompt)
        text = (r.text or "EMPTY").strip()[:20]
        print(f"Call {i+1}: OK   -> {text}")
        successes += 1
    except Exception as e:
        msg = str(e)
        if "503" in msg:
            code = "503"
        elif "429" in msg:
            code = "429"
        else:
            code = "OTHER"
        print(f"Call {i+1}: FAIL -> {code}")
        failures += 1
    time.sleep(2)

print("=" * 50)
print(f"Result: {successes}/{n_tests} succeeded, {failures}/{n_tests} failed")
if failures == 0:
    print("API is fully stable right now.")
elif successes == 0:
    print("API is fully down for this model right now — server issue confirmed.")
else:
    print("API is INTERMITTENT — some 503, some succeed. Retry wrapper handles it.")