#!/usr/bin/env bash
# Install the desktop launcher and, when homeassistant.conf exists, the host
# side of the "install in Home Assistant" button. Run again after moving the
# checkout. Undo with: contrib/install.sh uninstall
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF="$HOME/.config/piper-trainer"
UNITS="$HOME/.config/systemd/user"
APP="$HOME/.local/share/applications/piper-trainer.desktop"

if [[ "${1:-}" == uninstall ]]; then
    systemctl --user disable --now piper-trainer-deploy.path piper-trainer.service 2>/dev/null || true
    rm -f "$UNITS"/piper-trainer{.service,-deploy.service,-deploy.path} "$APP"
    systemctl --user daemon-reload
    echo "removed; settings stay in $CONF"
    exit 0
fi

[[ -f "$CONF/launcher.conf" ]] || {
    echo "create $CONF/launcher.conf first (see contrib/desktop/piper-trainer-app)" >&2; exit 1; }
mkdir -p "$UNITS" "$(dirname "$APP")"

cat > "$UNITS/piper-trainer.service" <<U
[Unit]
Description=piper-trainer

[Service]
EnvironmentFile=$CONF/launcher.conf
Environment=CONTAINER_NAME=piper-trainer
ExecStart="$REPO/run.sh" serve
# the trainer writes last.ckpt when asked to stop
TimeoutStopSec=60
U

if [[ -f "$CONF/homeassistant.conf" ]]; then
    ws="$(sed -n 's/^WORKSPACE=//p' "$CONF/homeassistant.conf" | tail -1)"
    mkdir -p "$ws/.deploy/requests" "$ws/.deploy/results"
    cat > "$UNITS/piper-trainer-deploy.path" <<U
[Unit]
Description=Voices waiting for installation in Home Assistant

[Path]
DirectoryNotEmpty=$ws/.deploy/requests

[Install]
WantedBy=default.target
U
    cat > "$UNITS/piper-trainer-deploy.service" <<U
[Unit]
Description=Install a voice in Home Assistant

[Service]
Type=oneshot
ExecStart="$REPO/contrib/homeassistant/piper-trainer-deploy"
U
fi

cat > "$APP" <<U
[Desktop Entry]
Type=Application
Name=Piper Trainer
Comment=Train voices for Piper and Home Assistant
Comment[de]=Stimmen für Piper und Home Assistant trainieren
Exec="$REPO/contrib/desktop/piper-trainer-app"
Icon=audio-input-microphone
Categories=AudioVideo;Audio;
Actions=stop;

[Desktop Action stop]
Name=Stop Piper Trainer
Name[de]=Piper Trainer beenden
Exec="$REPO/contrib/desktop/piper-trainer-app" stop
U

systemctl --user daemon-reload
if [[ -f "$CONF/homeassistant.conf" ]]; then
    systemctl --user enable --now piper-trainer-deploy.path
fi
echo "installed: Piper Trainer is in the application menu"
