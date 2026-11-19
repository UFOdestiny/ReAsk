# Shared launcher initialization. Parse .env through prefixq.config, exactly as Python does.
PREFIXQ_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PREFIXQ_REPO_ROOT" || return 1
# Bootstrap interpreter can be supplied by the caller; PYTHON from .env applies afterwards.
PREFIXQ_EXPORTS="$("${PYTHON:-python}" -m prefixq.config --shell)" || return 1
eval "$PREFIXQ_EXPORTS"
unset PREFIXQ_EXPORTS
PY="${PYTHON:-python}"
mkdir -p "$EXP_ROOT/logs"
