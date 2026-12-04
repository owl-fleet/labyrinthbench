#!/usr/bin/env bash
#
# pre-push-scan.sh — pre-push secret gate for owl-fleet/labyrinthbench
#
# WHAT THIS IS
#   The public repo owl-fleet/labyrinthbench is authored directly (no
#   fresh-history extraction step), and GitHub push protection is not
#   available on the org's Team plan for private repos — so once the repo
#   goes public there is no server-side secret scan backstop. This script
#   is the airlock: it greps the working tree for homelab-identifying
#   patterns (operator identity, LAN topology, internal service names,
#   credential shapes, private lab-notebook paths) plus a gitleaks pass,
#   and refuses to let a push happen if anything trips.
#
# INSTALL
#   Installed as .git/hooks/pre-push via a one-line shim (this script is
#   version-controlled at scripts/pre-push-scan.sh; hooks are not, so the
#   shim is what actually lives at .git/hooks/pre-push):
#
#     #!/usr/bin/env bash
#     exec "$(git rev-parse --show-toplevel)/scripts/pre-push-scan.sh"
#
#   This script can also be run standalone (`bash scripts/pre-push-scan.sh`)
#   from anywhere inside the tree for a manual check.
#
# USAGE
#   scripts/pre-push-scan.sh [--require-gitleaks]
#
#   --require-gitleaks   Treat gitleaks as mandatory: if docker isn't usable
#                         or the gitleaks image/container can't run, that is
#                         an ERROR (exit 2), not a warned-and-skipped PASS.
#                         Without it, docker being unavailable is unchanged:
#                         a loud warning, gitleaks skipped, no failure.
#
# EXIT STATUS
#   0 — clean: no category had hits after allowlist filtering, and gitleaks
#       (if it ran) found nothing.
#   1 — dirty: at least one category had hits, or gitleaks ran and found a
#       real leak (gitleaks exit 1). This is a verdict, never a tooling
#       failure.
#   2 — errored: gitleaks could not be run to a verdict at all — the image
#       couldn't be pulled, the container couldn't start, gitleaks itself
#       exited with something other than 0/1, or (with --require-gitleaks)
#       docker wasn't usable in the first place. No leak verdict was
#       reached, so this is never conflated with exit 1.
#
# DESIGN NOTES
#   - Never prints a matched secret VALUE, anywhere, for any category —
#     only file:line + category label. This applies uniformly (pattern
#     hits and gitleaks alike) so the hook's own output is safe to paste
#     into chat/CI logs.
#   - The literal trigger strings this script hunts for (operator username,
#     internal service names, host mount paths, etc.) are written with a
#     harmless single-char bracket around one character each — e.g. the
#     internal service names bracket their hyphen/underscore separators, and
#     the operator-identity pattern spells every letter as a one-character
#     class (which also makes it case-insensitive) — so the regex still
#     matches the real string in target files, but the PATTERN DEFINITION
#     text sitting here in this script does not literal-match its own regex.
#     That means this script is swept like any other tracked file instead of
#     being carved out as an exception.
#     Adding an alternative therefore means checking it against the WHOLE
#     definition line, not just its own text: a broad alternative can match a
#     narrower sibling's UN-tricked literal. (A bare-name alternative plus a
#     `mirror[-]`-prefixed one spelling the same name out is exactly that
#     collision — keep the broad one and drop the prefixed sibling, which the
#     broad one subsumes anyway.)

set -uo pipefail

# ---------------------------------------------------------------------------
# Args.
# ---------------------------------------------------------------------------
REQUIRE_GITLEAKS=0
for arg in "$@"; do
    case "$arg" in
        --require-gitleaks) REQUIRE_GITLEAKS=1 ;;
        *)
            echo "pre-push-scan: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Locate repo root. Prefer git (tracked-file semantics); fall back to the
# script's parent-parent dir so this also works standing alone in a plain
# directory (no .git yet — e.g. during authoring/staging).
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"

IS_GIT=0
if ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)"; then
    IS_GIT=1
else
    ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd -P)"
fi

cd -- "$ROOT" || { echo "pre-push-scan: cannot cd to repo root ($ROOT)" >&2; exit 2; }

# ---------------------------------------------------------------------------
# Build the file list to scan.
#   - git repo:    `git ls-files` (tracked-file semantics — respects
#                  .gitignore, so build junk under gitignored dirs never
#                  needs to be swept in the first place).
#   - plain dir:   `find`, pruning the same directories by hand.
# Either way, apply the same hard excludes on top: .git, node_modules,
# _site, package-lock.json (belt-and-suspenders even under git, since a
# lockfile is usually tracked, not gitignored).
# ---------------------------------------------------------------------------
RAW_FILES="$(mktemp)"
FILES="$(mktemp)"
trap 'rm -f "$RAW_FILES" "$FILES" "${HITS_RAW:-}" "${HITS_FILTERED:-}"' EXIT

if [[ "$IS_GIT" -eq 1 ]]; then
    git ls-files -z > "$RAW_FILES"
else
    find . \
        \( -name .git -o -name node_modules -o -name _site \) -prune -o \
        -type f -print0 > "$RAW_FILES"
fi

# Strip the hard excludes (path components node_modules/_site anywhere,
# any package-lock.json, anything under .git/) regardless of source.
tr '\0' '\n' < "$RAW_FILES" \
    | sed 's#^\./##' \
    | grep -Ev '(^|/)\.git(/|$)' \
    | grep -Ev '(^|/)node_modules(/|$)' \
    | grep -Ev '(^|/)_site(/|$)' \
    | grep -Ev '(^|/)package-lock\.json$' \
    > "$FILES"

# ---------------------------------------------------------------------------
# Pattern battery. One ERE per category; multiple literal forms are joined
# with `|`. Literal (non-regex-metachar) trigger strings are bracket-tricked
# — see DESIGN NOTES above — purely so this file doesn't flag itself; the
# functional match against real target files is unaffected.
# ---------------------------------------------------------------------------
CATEGORY_ORDER=(
    operator-identity
    email-addresses
    lan-ips
    host-paths
    pem-blocks
    dsn-shapes
    api-key-shapes
    internal-service-names
    private-notebook-paths
)

declare -A CATEGORY_PATTERN=(
    # Operator identity. Written as one character class per letter rather than the old
    # single-case literal, which matched the lowercase account token and no other casing
    # (an all-caps or camel-case spelling walked straight through). The per-letter form is
    # case-insensitive AND needs no bracket trick to stop matching its own definition — and
    # unlike a prose example, it cannot accidentally spell the token out in this comment.
    # The author's REAL NAME is deliberately not a trigger: LICENSE and CITATION.cff carry
    # his public byline on purpose. The leak shape is the homelab ACCOUNT token.
    [operator-identity]='[jJ][wW][dD][eE][aA][vV][eE][rR]'
    [email-addresses]='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
    # Private-network addresses: all three RFC1918 blocks (172.16/12 was missing), the
    # 100.64/10 CGNAT range Tailscale hands out, link-local v4, IPv6 ULA/link-local, and
    # mDNS/LAN hostnames. The trailing class on the hostname form keeps `x.language` and
    # `settings.local.json` from matching.
    [lan-ips]='192\.168\.[0-9]+\.[0-9]+|10\.[0-9]+\.[0-9]+\.[0-9]+|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]+|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+|169\.254\.[0-9]+\.[0-9]+|f[cd][0-9a-f]{2}:[0-9a-f:]+|fe80::[0-9a-f:]+|[A-Za-z0-9_-]+\.(local|lan)([^A-Za-z0-9._-]|$)'
    [host-paths]='[/]mnt[/]|[/]boot[/]config[/]|~[/]projects[/]|[/]root[/]\.claude|[/]etc[/]sanoid|[/]var[/]lib[/]pve'
    [pem-blocks]='-----BEGIN[^-]*PRIVATE KEY-----|PuTTY[-]User[-]Key[-]File|ssh[-](rsa|ed25519|dss) AAAA'
    # Connection strings: any of the common DB/broker schemes, with or without embedded
    # credentials (a creds-free DSN still names an internal host), plus the libpq password env.
    [dsn-shapes]='(postgres(ql)?|mysql|mongodb(\+srv)?|redis|amqp|mssql|clickhouse):[/][/]|PGPASSWORD[=]'
    [api-key-shapes]='sk-[A-Za-z0-9]{16,}|sk[-]ant[-][A-Za-z0-9_-]{16,}|gh[opsu]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|xox[a-z]-[A-Za-z0-9-]+|AIza[0-9A-Za-z_-]{20,}|glpat-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{30,}|dop_v1_[a-f0-9]{32,}|ya29\.[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}'
    # Internal service names. The old list was eight literals, so the container names this
    # repo's own docstrings actually use (wali[-]ui, the ingestion worker, the sandbox
    # harness) sailed through. Now: the AI + infra stack's container names, the host name, and
    # loopback on the internal service ports. `ingestion[-]worker` is the broad form and
    # subsumes the dev-/lab-/mirror- prefixed ones. `mirror[-]` is NOT broad here — "mirror-
    # image" is ordinary English. Deliberately absent, with reasons, because they are product
    # or English words that occur innocently in this tree: timescaledb (named in two committed
    # DEG manifests), prometheus (a pip dependency), grafana, toolbox.
    [internal-service-names]='oath[-]proxy|oath[d]|OATHD[_]|X[-]Oath[-]Token|wali[-]eval|wali[-]ui|wali[-]mcp|walis[e]rv|ingestion[-]worker|(dev|mirror)[-]timescaledb|thunderdom[e]|lb[-]sandbox[-]harness|labyrinth[-]bench[-]sandbox|compendium[-]lab[-]db|gravity[-](db|lab)|llama[-](embed|rerank)|wyoming[-]openai|mcp[-]grafana|searxn[g]|dealhunt[e]r|cloudflare[d]|alertmanage[r]|chrono[s]|pihol[e]|traefi[k]|frigat[e]|(localhost|127\.0\.0\.1|0\.0\.0\.0):(11435|11438|11439|11440|8002|8003|8082|8091|9102|5434)'
    # Private-notebook paths: the notebook's other top-level trees (_meta, system, user, hud)
    # and the monorepo's own session furniture, not just the one projects subtree.
    [private-notebook-paths]='knowledge[/](projects|_meta|system|user|hud)|lb[-]hud[-]orchestration|plans[/]lb[-]|todo[-](ai|infra|knowledge)\.md|\.pi[-]cell|appdata[/]compose|fronts[_-]tree|eval[_]a[_]rulings'
)

# ---------------------------------------------------------------------------
# Allowlist — narrowly scoped, file+literal, never pattern-wide. Structured
# as an array so future exceptions are one line each. Each entry is an ERE
# applied to a full `file:line:content` hit line; a hit is dropped if it
# matches ANY allowlist entry.
# ---------------------------------------------------------------------------
ALLOWLIST=(
    # QUICKSTART.md's documented generic example for the
    # host.docker.internal workaround.
    '^QUICKSTART\.md:[0-9]+:.*192\.168\.1\.50'
)

is_allowlisted() {
    local hit_line="$1"
    local rule
    for rule in "${ALLOWLIST[@]}"; do
        if [[ "$hit_line" =~ $rule ]]; then
            return 0
        fi
    done
    return 1
}

# ---------------------------------------------------------------------------
# Run the battery. For each category: grep -n over the file list (content
# kept only long enough to apply the allowlist), then strip the matched
# content down to file:line before anything is printed or counted — never
# echo a matched value.
# ---------------------------------------------------------------------------
OVERALL_FAIL=0
declare -A CATEGORY_RESULT

echo "== pre-push-scan: pattern battery =="

for cat in "${CATEGORY_ORDER[@]}"; do
    pattern="${CATEGORY_PATTERN[$cat]}"
    HITS_RAW="$(mktemp)"
    HITS_FILTERED="$(mktemp)"

    : > "$HITS_RAW"
    while IFS= read -r f; do
        [[ -f "$f" ]] || continue
        grep -EnI -- "$pattern" "$f" 2>/dev/null | while IFS= read -r line; do
            printf '%s:%s\n' "$f" "$line"
        done >> "$HITS_RAW"
    done < "$FILES"

    : > "$HITS_FILTERED"
    while IFS= read -r hit; do
        [[ -z "$hit" ]] && continue
        if ! is_allowlisted "$hit"; then
            printf '%s\n' "$hit" >> "$HITS_FILTERED"
        fi
    done < "$HITS_RAW"

    count="$(wc -l < "$HITS_FILTERED" | tr -d ' ')"
    if [[ "$count" -gt 0 ]]; then
        CATEGORY_RESULT[$cat]="FAIL ($count hit(s))"
        OVERALL_FAIL=1
        echo "[FAIL] $cat — $count hit(s):"
        # file:line only — never the matched content.
        awk -F: '{print "    " $1 ":" $2}' "$HITS_FILTERED"
    else
        CATEGORY_RESULT[$cat]="PASS"
    fi

    rm -f "$HITS_RAW" "$HITS_FILTERED"
done

echo
echo "== category summary =="
for cat in "${CATEGORY_ORDER[@]}"; do
    printf '  %-24s %s\n' "$cat" "${CATEGORY_RESULT[$cat]}"
done

# ---------------------------------------------------------------------------
# Gitleaks pass. Optional dependency by default: run it if docker is usable,
# warn loudly (but don't fail) if it isn't — unless --require-gitleaks was
# given, in which case docker being unusable is an ERROR, not a skip.
#
# A non-zero exit from `docker run` is NOT automatically "leaks detected":
# docker itself fails with 125/126/127 when it can't even start the
# container, and gitleaks can exit with codes other than 0 (clean) or 1
# (leaks found) on its own internal errors. Only exit 1 from the gitleaks
# container is a real finding; everything else that keeps us from reaching
# a verdict is ERROR (exit 2), never FAIL (exit 1) — a tooling failure is
# not a leak accusation.
# ---------------------------------------------------------------------------
echo
echo "== gitleaks =="
GITLEAKS_STATUS="skipped"
GITLEAKS_IMAGE="ghcr.io/gitleaks/gitleaks:latest"

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    if ! docker image inspect "$GITLEAKS_IMAGE" >/dev/null 2>&1; then
        docker pull "$GITLEAKS_IMAGE" >/dev/null 2>&1
        PULL_STATUS=$?
        if [[ "$PULL_STATUS" -ne 0 ]]; then
            GITLEAKS_STATUS="ERROR"
            echo "[ERROR] gitleaks — could not run (image pull failed, docker exit $PULL_STATUS)"
        fi
    fi

    if [[ "$GITLEAKS_STATUS" != "ERROR" ]]; then
        docker run --rm -v "$PWD:/scan" "$GITLEAKS_IMAGE" dir /scan --no-banner --exit-code 1
        RUN_STATUS=$?
        if [[ "$RUN_STATUS" -eq 0 ]]; then
            GITLEAKS_STATUS="PASS"
            echo "[PASS] gitleaks — no leaks found"
        elif [[ "$RUN_STATUS" -eq 1 ]]; then
            GITLEAKS_STATUS="FAIL"
            OVERALL_FAIL=1
            echo "[FAIL] gitleaks — leaks detected (see output above)"
        else
            case "$RUN_STATUS" in
                125) cause="docker could not start the container" ;;
                126) cause="container command not executable" ;;
                127) cause="container command not found" ;;
                *)   cause="gitleaks exited $RUN_STATUS" ;;
            esac
            GITLEAKS_STATUS="ERROR"
            echo "[ERROR] gitleaks — could not run ($cause, docker exit $RUN_STATUS)"
        fi
    fi
elif [[ "$REQUIRE_GITLEAKS" -eq 1 ]]; then
    GITLEAKS_STATUS="ERROR"
    echo "[ERROR] gitleaks required but unavailable"
else
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "!! WARNING: docker not available — gitleaks scan SKIPPED.            !!"
    echo "!! The pattern battery above is NOT a substitute for gitleaks;       !!"
    echo "!! this push is going out without a gitleaks pass.                  !!"
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
fi

# ---------------------------------------------------------------------------
# Verdict. ERROR (gitleaks never reached a verdict) is checked first so it
# can never be reported as exit 1 — a tooling failure is not a leak finding.
# ---------------------------------------------------------------------------
echo
echo "== gitleaks: $GITLEAKS_STATUS =="
if [[ "$GITLEAKS_STATUS" == "ERROR" ]]; then
    echo "== VERDICT: ERROR — gitleaks did not reach a verdict; see above. =="
    exit 2
fi
if [[ "$OVERALL_FAIL" -ne 0 ]]; then
    echo "== VERDICT: FAIL — do not push. Review hits above. =="
    exit 1
fi
echo "== VERDICT: PASS — clean. =="
exit 0
