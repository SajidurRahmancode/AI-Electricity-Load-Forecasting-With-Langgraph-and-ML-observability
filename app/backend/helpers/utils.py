import os

def is_truthy_env(env_var_name: str, default: str = "false") -> bool:
    """Check if an environment variable is set to a truthy value (true, 1, yes)."""
    val = os.getenv(env_var_name, default).strip().lower()
    return val in {"true", "1", "yes", "on", "t", "y"}
