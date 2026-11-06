#!/bin/sh
# PostToolUse hook (Edit|Write): bring the file Claude just wrote to the state
# CI's lint job checks, using the repo's pinned ruff. Python files are
# lint-fixed first (removing an import can leave a blank line) and then
# formatted; Markdown is only formatted, because `ruff format --check .` covers
# the code blocks in docs. Problems ruff cannot fix are fed back to Claude
# (exit 2). --force-exclude keeps ruff's excludes (and .gitignore) in force for
# explicitly named files.

f=$(jq -r '.tool_input.file_path // empty')
case "$f" in
    "$CLAUDE_PROJECT_DIR"/*) ;;
    *) exit 0 ;;
esac
case "$f" in
    *.py | *.pyi | *.md) ;;
    *) exit 0 ;;
esac
[ -f "$f" ] || exit 0

ruff="$CLAUDE_PROJECT_DIR/.venv/bin/ruff"
[ -x "$ruff" ] || exit 0

status=0
case "$f" in
    *.py | *.pyi)
        if ! out=$("$ruff" check --fix --force-exclude --quiet "$f" 2>&1); then
            printf 'ruff check found problems it cannot fix in %s:\n%s\n' "$f" "$out" >&2
            status=2
        fi
        ;;
esac
if ! out=$("$ruff" format --force-exclude --quiet "$f" 2>&1); then
    printf 'ruff format failed on %s:\n%s\n' "$f" "$out" >&2
    status=2
fi
exit $status
