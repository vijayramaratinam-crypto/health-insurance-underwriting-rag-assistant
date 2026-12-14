"""One thin LLM client for several providers, all through the OpenAI-compatible Chat API.

Set in .env:  LLM_PROVIDER = azure | openai | gemini | ollama | anthropic | offline
              LLM_MODEL    = model / deployment name   (defaults below)
              plus the provider's API key variable.
"""
import os

DEFAULTS = {
    "openai": ("OPENAI_API_KEY", None, "gpt-4o-mini"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-flash-latest"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/", "claude-haiku-5-5"),
    "ollama": (None, "http://localhost:11434/v1", "llama3.1:8b"),
}


TIMEOUT = float(os.getenv("LLM_TIMEOUT_S", "60"))  # never hang the UI
RETRIES = int(os.getenv("LLM_RETRIES", "4"))  # SDK retries 429/5xx (e.g. Gemini 503 "overloaded") with backoff


def provider() -> str:
    """Configured provider; falls back to 'offline' when its API key is left blank."""
    p = os.getenv("LLM_PROVIDER", "offline").lower()
    key_var = "AZURE_OPENAI_API_KEY" if p == "azure" else DEFAULTS.get(p, (None,))[0]
    if key_var and not os.getenv(key_var, "").strip():
        return "offline"
    return p


def model_name() -> str:
    p = provider()
    if p == "offline":
        return "-"
    return os.getenv("LLM_MODEL") or DEFAULTS.get(p, (None, None, "?"))[2]


def chat(system: str, user: str) -> str:
    p = provider()
    if p == "azure":
        from openai import AzureOpenAI
        client = AzureOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                             azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                             api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                             timeout=TIMEOUT, max_retries=RETRIES)
        model = os.environ["LLM_MODEL"]  # your deployment name
    else:
        from openai import OpenAI
        key_var, base_url, default_model = DEFAULTS[p]
        client = OpenAI(api_key=os.environ[key_var] if key_var else "ollama", base_url=base_url,
                        timeout=TIMEOUT, max_retries=RETRIES)
        model = os.getenv("LLM_MODEL", default_model)
    resp = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content
