#!/usr/bin/env bash
# One-time SSH setup for the EPFL RCP jumphost.
# Each teammate runs this once, with their OWN GASPAR account. Never share keys.
#
# What it does:
#   1. Creates an ed25519 key pair (or reuses yours if you already have one)
#   2. Adds a "Host rcp" alias to ~/.ssh/config (a rerun replaces the block it wrote before)
#   3. Installs your public key on the jumphost (asks for your GASPAR password once)
#   4. Tests the login and saves your UID/GID to ~/.rcp_identity.env (needed for the Docker build later)
#
# Usage:
#   ./setup_rcp_ssh.sh                      # asks for your GASPAR username
#   ./setup_rcp_ssh.sh <gaspar>
#   RCP_HOST=haas001.rcp.epfl.ch ./setup_rcp_ssh.sh <gaspar>   # if you were given a different jumphost
#
# Windows: run it from Git Bash (not WSL), so VS Code sees the same ~/.ssh/config.

set -euo pipefail

RCP_HOST="${RCP_HOST:-jumphost.rcp.epfl.ch}"
ALIAS="${RCP_ALIAS:-rcp}"
KEY="$HOME/.ssh/id_ed25519"
CONFIG="$HOME/.ssh/config"
IDENTITY_FILE="$HOME/.rcp_identity.env"

GASPAR="${1:-}"
if [[ -z "$GASPAR" ]]; then
  read -rp "GASPAR username: " GASPAR
fi
if [[ -z "$GASPAR" ]]; then
  echo "No username given, stopping." >&2
  exit 1
fi
if [[ "$GASPAR" == *@* ]]; then
  echo "That looks like an email. Use your short GASPAR username (e.g. gduric), not your email." >&2
  exit 1
fi

echo "==> Setting up SSH for $GASPAR@$RCP_HOST (alias: $ALIAS)"
echo "    You need to be on EPFL Wi-Fi or the EPFL VPN for steps 3 and 4."

mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"

# --- 1. Key pair --------------------------------------------------------------
if [[ -f "$KEY" ]]; then
  echo "==> Found existing key $KEY, reusing it."
else
  echo "==> Generating a new ed25519 key."
  echo "    You'll be asked for a passphrase: recommended, the agent/Keychain will remember it."
  ssh-keygen -t ed25519 -C "$GASPAR@epfl-rcp" -f "$KEY"
fi

# --- 2. Alias in ~/.ssh/config --------------------------------------------------
# Blocks written by this script sit between BEGIN/END markers, so a rerun
# (e.g. with a different host or username) replaces them instead of keeping stale values.
BEGIN_MARK="# >>> setup_rcp_ssh.sh ($ALIAS) >>>"
END_MARK="# <<< setup_rcp_ssh.sh ($ALIAS) <<<"
OLD_MARK="# Added by setup_rcp_ssh.sh"   # header used by the first version of this script

touch "$CONFIG"
chmod 600 "$CONFIG"

# Remove any block this script wrote earlier (new or old format)
TMP_CONFIG="$(mktemp)"
awk -v begin="$BEGIN_MARK" -v end="$END_MARK" -v old="$OLD_MARK" -v alias="$ALIAS" '
  $0 == begin { skip = "new"; next }
  skip == "new" { if ($0 == end) skip = ""; next }
  $0 == old   { skip = "old"; next }
  skip == "old" {
    if ($0 ~ "^[[:space:]]*Host[[:space:]]+" alias "([[:space:]]|$)" || $0 ~ /^[[:space:]]+[^[:space:]]/) next
    skip = ""
  }
  { print }
' "$CONFIG" > "$TMP_CONFIG"

if ! cmp -s "$CONFIG" "$TMP_CONFIG"; then
  echo "==> Removing the old '$ALIAS' block this script wrote before."
fi

# Any 'Host <alias>' still left was written by hand: don't touch it, ask the user
if grep -qE "^[[:space:]]*Host[[:space:]]+(.*[[:space:]])?$ALIAS([[:space:]]|$)" "$TMP_CONFIG"; then
  rm -f "$TMP_CONFIG"
  echo "" >&2
  echo "!! $CONFIG already has a 'Host $ALIAS' block that this script didn't write:" >&2
  grep -A8 -E "^[[:space:]]*Host[[:space:]]+(.*[[:space:]])?$ALIAS([[:space:]]|$)" "$CONFIG" >&2
  echo "" >&2
  echo "   Delete that block (or rename it), then run this script again." >&2
  exit 1
fi

{
  echo "$BEGIN_MARK"
  echo "Host $ALIAS"
  echo "    HostName $RCP_HOST"
  echo "    User $GASPAR"
  echo "    IdentityFile $KEY"
  echo "    AddKeysToAgent yes"
  if [[ "$(uname)" == "Darwin" ]]; then
    echo "    UseKeychain yes"
  fi
  echo "    ServerAliveInterval 60"
  echo "$END_MARK"
} >> "$TMP_CONFIG"

cat "$TMP_CONFIG" > "$CONFIG"   # keeps the file's permissions
rm -f "$TMP_CONFIG"
echo "==> '$ALIAS' now points to $GASPAR@$RCP_HOST in $CONFIG"

# --- 3. Install the public key on the jumphost ---------------------------------
echo "==> Installing your public key on $RCP_HOST."
echo "    Enter your GASPAR password when asked (this should be the last time)."
if command -v ssh-copy-id >/dev/null 2>&1; then
  ssh-copy-id -i "$KEY.pub" "$ALIAS"
else
  # Fallback for systems without ssh-copy-id (e.g. Git Bash on Windows)
  ssh "$ALIAS" 'umask 077; mkdir -p ~/.ssh; key=$(cat); grep -qxF "$key" ~/.ssh/authorized_keys 2>/dev/null || echo "$key" >> ~/.ssh/authorized_keys' < "$KEY.pub"
fi

# --- 4. Test the login and record UID/GID --------------------------------------
echo "==> Testing the login."
echo "    If it asks for your KEY PASSPHRASE: fine, that's expected."
echo "    If it asks for your GASPAR PASSWORD: the key wasn't accepted, tell the team."
ssh "$ALIAS" 'printf "LDAP_USERNAME=%s\nLDAP_UID=%s\nLDAP_GROUPNAME=%s\nLDAP_GID=%s\n" "$(id -un)" "$(id -u)" "$(id -gn)" "$(id -g)"' > "$IDENTITY_FILE"

echo "==> Your RCP identity (saved to $IDENTITY_FILE, used later for the Docker build):"
cat "$IDENTITY_FILE"

echo ""
echo "Done! From now on:"
echo "    ssh $ALIAS"
echo "    rsync -avP <local-path> $ALIAS:<remote-path>"
echo "    VS Code: Remote-SSH -> Connect to Host -> $ALIAS"