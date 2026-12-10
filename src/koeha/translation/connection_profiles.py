"""Saved translation connections; credentials are kept outside the settings file."""
from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlsplit, urlunsplit

BUILTIN_PROVIDER = "builtin"
DEFAULT_BUILTIN_PROFILE_ID = "builtin"

PROVIDERS = {
    "builtin": ("Built-in Local (KOEHA)", "http://127.0.0.1:8080/v1"),
    "custom": ("OpenAI-compatible API", "http://127.0.0.1:8080/v1"),
    "lmstudio": ("LM Studio", "http://127.0.0.1:1234/v1"),
    "ollama": ("Ollama", "http://127.0.0.1:11434/v1"),
}


def is_builtin_provider(provider: str) -> bool:
    return provider == BUILTIN_PROVIDER


def default_translation_profiles(model_id: str) -> list["ConnectionProfile"]:
    return [
        ConnectionProfile(
            DEFAULT_BUILTIN_PROFILE_ID,
            PROVIDERS[BUILTIN_PROVIDER][0],
            BUILTIN_PROVIDER,
            PROVIDERS[BUILTIN_PROVIDER][1],
            model_id,
            temperature=0.0,
            top_p=None,
        )
    ]


def base_url(url, provider="custom"):
    url = url.strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Enter an HTTP or HTTPS server URL")
    if parts.username is not None or parts.password is not None or "?" in url or "#" in url:
        raise ValueError("Use a server base URL without credentials, query or fragment")
    _ = parts.port  # reject invalid port numbers
    if provider not in {"custom", BUILTIN_PROVIDER} and not parts.path:
        url = urlunsplit((parts.scheme, parts.netloc, "/v1", "", ""))
    return url


def is_loopback_url(url):
    """True only for URLs whose host is literally this machine."""
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


HTTP_WARNING = "HTTP warning: API keys and translation text are sent unencrypted over the network."


def uses_remote_http(url):
    try:
        normalized = base_url(url)
    except ValueError:
        return False
    return urlsplit(normalized).scheme == "http" and not is_loopback_url(normalized)


@dataclass
class ConnectionProfile:
    id: str
    name: str
    provider: str = "custom"
    url: str = "http://127.0.0.1:8080/v1"
    model: str = ""
    temperature: float | None = 0.0
    top_p: float | None = None

    @property
    def credential_id(self):
        return "profile:" + self.id

    def validate(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Invalid connection profile ID")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Enter a profile name")
        if self.provider not in PROVIDERS:
            raise ValueError("Unknown translation provider")
        if not isinstance(self.model, str) or not isinstance(self.url, str):
            raise ValueError("Invalid connection profile model or URL")
        for label, value, maximum in (("Temperature", self.temperature, 2), ("Top P", self.top_p, 1)):
            if value is not None and (type(value) not in (int, float) or not 0 <= value <= maximum):
                raise ValueError(f"{label} must be between 0 and {maximum}")
        base_url(self.url, self.provider)
