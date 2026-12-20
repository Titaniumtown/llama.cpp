#!/usr/bin/env bash
# Run opt-in SYCL test-backend-ops matrices covering S-0003, S-0077, S-0078, S-0079, and S-0167.
set -euo pipefail

BIN=""
BACKEND="SYCL0"
SLICE="all"
DRY_RUN=0
EXTRA_PARAMS=""

usage() {
    cat <<'EOF'
Usage: test-sycl-env-matrix.sh [--bin PATH] [--backend NAME] [--slice SLICE] [-p REGEX] [--dry-run]

Slices: all, s0003, s0077, s0078, s0079, s0167
EOF
}

need_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "Missing argument for $2" >&2
        usage >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bin)     need_arg $# "$1"; BIN="$2"; shift 2 ;;
        --backend) need_arg $# "$1"; BACKEND="$2"; shift 2 ;;
        --slice)   need_arg $# "$1"; SLICE="$2"; shift 2 ;;
        -p)        need_arg $# "$1"; EXTRA_PARAMS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *)         echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$BIN" ]]; then
    for cand in "./build/bin/test-backend-ops" "./bin/test-backend-ops" "$(command -v test-backend-ops || true)"; do
        if [[ -n "$cand" && -x "$cand" ]]; then
            BIN="$cand"
            break
        fi
    done
fi
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
    echo "test-backend-ops binary not found; pass --bin PATH" >&2
    exit 1
fi

run_case() {
    local label="$1"
    local envs="$2"
    shift 2
    local has_p=0
    local arg
    for arg in "$@"; do
        if [[ "$arg" == "-p" ]]; then
            has_p=1
            break
        fi
    done
    local cmd=("$BIN" -b "$BACKEND" "$@")
    if [[ -n "$EXTRA_PARAMS" && "$has_p" -eq 0 ]]; then
        cmd+=(-p "$EXTRA_PARAMS")
    fi
    echo "=== [$label] $envs ${cmd[*]} ==="
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    env $envs "${cmd[@]}"
}

run_s0003() {
    run_case "s0003-xmx-mul-mat" "GGML_SYCL_XMX_MAX_COLS=80" -o MUL_MAT -p "${EXTRA_PARAMS:-warm=1}"
    run_case "s0003-xmx-glu"     "GGML_SYCL_XMX_MAX_COLS=80 GGML_SYCL_XMX_GLU_MAX_COLS=16" -o MUL_MAT_FUSION -p "${EXTRA_PARAMS:-warm=1}"
    run_case "s0003-warm-add"    "GGML_SYCL_XMX_MAX_COLS=80 GGML_SYCL_XMX_GLU_MAX_COLS=16" -o ADD -p "${EXTRA_PARAMS:-type_gate=|^type=(q2_K|q3_K|q4_0|q4_K|q5_K|q6_K|q8_0|iq4_xs|iq4_nl|iq3_s|iq3_xxs),(m|n)=}"
}

run_s0077() {
    local graph_bin
    graph_bin="$(dirname "$BIN")/test-sycl-graph"
    if [[ -x "$graph_bin" ]]; then
        echo "=== [s0077-standalone-default] GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1 $graph_bin ==="
        if [[ "$DRY_RUN" -ne 1 ]]; then
            GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1 "$graph_bin"
        fi
        echo "=== [s0077-standalone-f16] GGML_SYCL_DYNAMIC_PRECISION=F16 GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1 $graph_bin ==="
        if [[ "$DRY_RUN" -ne 1 ]]; then
            GGML_SYCL_DYNAMIC_PRECISION=F16 GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1 "$graph_bin"
        fi
    fi
    run_case "s0077-graph-replay" "GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1" replay --replay 4 -o MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,RMS_NORM
    run_case "s0077-graph-replay-f16-mmid" "GGML_SYCL_DYNAMIC_PRECISION=F16 GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1" replay --replay 4 -o MUL_MAT_ID
}

run_s0078() {
    local prec
    for prec in F16 BF16 TF32 F32; do
        run_case "s0078-prec-$prec" "GGML_SYCL_DYNAMIC_PRECISION=$prec" -o MUL_MAT,MUL_MAT_ID
    done
    local sched
    for sched in 0 1 3; do
        run_case "s0078-mmid-sched-$sched" "GGML_SYCL_DYNAMIC_PRECISION=F16 GGML_SYCL_MMID_SCHED=$sched" -o MUL_MAT_ID
    done
    run_case "s0078-mmid-no-esimd" "GGML_SYCL_DYNAMIC_PRECISION=F16 GGML_SYCL_MMID_ESIMD=0" -o MUL_MAT_ID
}

run_s0079() {
    local support_out
    if [[ "$DRY_RUN" -eq 1 ]]; then
        run_case "s0079-split" "" -o MUL_MAT_SPLIT
        return 0
    fi
    support_out="$("$BIN" -b "$BACKEND" support --output csv -o MUL_MAT_SPLIT 2>/dev/null || true)"
    if ! grep -q ',"support","1","yes"' <<<"$support_out"; then
        echo "=== [s0079-split] skipped: <2 split devices on $BACKEND ==="
        return 0
    fi
    run_case "s0079-split" "" -o MUL_MAT_SPLIT
}

run_s0167() {
    run_case "s0167-dmmv-no-esimd" "GGML_SYCL_PRIORITIZE_DMMV=1 GGML_SYCL_ENABLE_ESIMD=0" -o MUL_MAT
    run_case "s0167-dmmv-esimd"    "GGML_SYCL_PRIORITIZE_DMMV=1 GGML_SYCL_ENABLE_ESIMD=1" -o MUL_MAT
    run_case "s0167-sparse-fa"     "GGML_SYCL_SPARSE_FA=1"                                 -o FLASH_ATTN_EXT,FA_KV_CACHE
    run_case "s0167-no-mkl-fa"     "GGML_SYCL_ENABLE_MKL_FA=0"                             -o FLASH_ATTN_EXT
    run_case "s0167-fa-onednn-0"   "GGML_SYCL_FA_ONEDNN=0"                                 -o FLASH_ATTN_EXT
    run_case "s0167-fa-onednn-1"   "GGML_SYCL_FA_ONEDNN=1"                                 -o FLASH_ATTN_EXT
    run_case "s0167-kv-q51-cache"  "GGML_SYCL_KV_REORDER_Q5_1=1"                           -o FA_KV_CACHE
    run_case "s0167-kv-q51-rows"   "GGML_SYCL_KV_REORDER_Q5_1=1"                           -o FLASH_ATTN_EXT -p "${EXTRA_PARAMS:-type_KV=q4_0.*set_rows=1}"
    run_case "s0167-indexer"       "GGML_SYCL_LIGHTNING_INDEXER=1"                         -o LIGHTNING_INDEXER
}

case "$SLICE" in
    all)   run_s0003; run_s0077; run_s0078; run_s0079; run_s0167 ;;
    s0003) run_s0003 ;;
    s0077) run_s0077 ;;
    s0078) run_s0078 ;;
    s0079) run_s0079 ;;
    s0167) run_s0167 ;;
    *)     echo "Unknown slice: $SLICE" >&2; exit 2 ;;
esac
