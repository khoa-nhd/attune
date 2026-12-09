def normalize_text(s: str) -> str:
    """Must match the Rust `normalize` rule exactly."""
    s = s.lower().replace("-", " ")
    s = "".join(c for c in s if c.isalnum() or c == "'" or c.isspace())
    return " ".join(s.split())
