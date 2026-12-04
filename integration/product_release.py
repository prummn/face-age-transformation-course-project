"""Shared release identity for native clients, packaging and publication."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = {
    'android': ('Android', 'apk', 'Android 7.1 及以上，较新 System WebView'),
    'windows-x64': ('Windows', 'zip', 'Windows 10/11 · 64 位'),
    'macos-arm64': ('macOS · Apple Silicon', 'zip', 'macOS 12 及以上 · M 系列芯片'),
    'macos-x64': ('macOS · Intel', 'zip', 'macOS 12 及以上 · Intel 芯片'),
    'linux-x64': ('Linux', 'tar.gz', 'Ubuntu 22.04 及兼容发行版 · 64 位'),
}


def release_config(root=None):
    base = Path(root) if root else Path(getattr(sys, '_MEIPASS', ROOT))
    data = json.loads((base / 'product/release.json').read_text(encoding='utf-8'))
    if not re.fullmatch(r'\d+\.\d+\.\d+', data['version']) or data['tag'] != 'v' + data['version']:
        raise ValueError('Release version and tag must agree')
    return data


def artifact_name(platform, config=None):
    config = config or release_config()
    return f"Shikongjing-{config['version']}-{platform}.{PLATFORMS[platform][1]}"
