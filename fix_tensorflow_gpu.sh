#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "ERROR: Activate the sleep_stage_detection environment first."
    exit 1
fi

PYTHON="$VIRTUAL_ENV/bin/python"

SITE_PACKAGES="$(
"$PYTHON" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"

TF_DIR="$SITE_PACKAGES/tensorflow"
NVIDIA_DIR="$SITE_PACKAGES/nvidia"

echo "Virtual environment: $VIRTUAL_ENV"
echo "Site-packages:       $SITE_PACKAGES"
echo "TensorFlow folder:   $TF_DIR"
echo "NVIDIA folder:       $NVIDIA_DIR"

if [[ ! -d "$TF_DIR" ]]; then
    echo "ERROR: TensorFlow is not installed in this environment."
    exit 1
fi

if [[ ! -d "$NVIDIA_DIR" ]]; then
    echo "ERROR: NVIDIA pip packages are not installed."
    exit 1
fi

echo
echo "Creating TensorFlow links to NVIDIA shared libraries..."

LINK_COUNT=0

while IFS= read -r -d '' LIBRARY; do
    LINK_NAME="$TF_DIR/$(basename "$LIBRARY")"
    ln -sfn "$LIBRARY" "$LINK_NAME"
    LINK_COUNT=$((LINK_COUNT + 1))
done < <(
    find "$NVIDIA_DIR" \
        -type f \
        -path "*/lib/*" \
        \( -name "*.so" -o -name "*.so.*" \) \
        -print0
)

echo "Created or refreshed $LINK_COUNT library links."

PTXAS_PATH="$(
    find "$NVIDIA_DIR" \
        -type f \
        -name "ptxas" \
        -print \
        -quit
)"

if [[ -n "$PTXAS_PATH" ]]; then
    ln -sfn "$PTXAS_PATH" "$VIRTUAL_ENV/bin/ptxas"
    echo "Linked ptxas: $VIRTUAL_ENV/bin/ptxas -> $PTXAS_PATH"
else
    echo "WARNING: ptxas was not found."
fi

ENV_SCRIPT="$VIRTUAL_ENV/bin/tensorflow_gpu_env.sh"

cat > "$ENV_SCRIPT" <<'ENV'
#!/usr/bin/env bash

_TF_SITE_PACKAGES="$(
"$VIRTUAL_ENV/bin/python" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"

_TF_NVIDIA_LIBRARY_PATH="$(
    find "$_TF_SITE_PACKAGES/nvidia" \
        -type d \
        -name lib \
        -print |
    paste -sd: -
)"

if [[ -n "$_TF_NVIDIA_LIBRARY_PATH" ]]; then
    export LD_LIBRARY_PATH="$_TF_NVIDIA_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export TF_FORCE_GPU_ALLOW_GROWTH=true

unset _TF_SITE_PACKAGES
unset _TF_NVIDIA_LIBRARY_PATH
ENV

chmod +x "$ENV_SCRIPT"

ACTIVATE_FILE="$VIRTUAL_ENV/bin/activate"

if ! grep -Fq 'tensorflow_gpu_env.sh' "$ACTIVATE_FILE"; then
    {
        echo
        echo '# TensorFlow NVIDIA library paths'
        echo 'source "$VIRTUAL_ENV/bin/tensorflow_gpu_env.sh"'
    } >> "$ACTIVATE_FILE"

    echo "Added automatic GPU-library setup to the environment activation file."
else
    echo "GPU-library setup is already present in the activation file."
fi

source "$ENV_SCRIPT"

echo
echo "Current NVIDIA library paths:"
printf '%s\n' "$LD_LIBRARY_PATH" | tr ':' '\n'

echo
echo "Repair completed."
