"""时空镜 — 打开应用并使用个人激活码登录。"""
import argparse
import json
from pathlib import Path
import sys
import webbrowser
from product_release import release_config


def main(argv=None):
    config = release_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version='Shikongjing ' + config['version'])
    parser.add_argument('--verify-output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.verify_output:
        args.verify_output.write_text(json.dumps(config, ensure_ascii=False), encoding='utf-8')
        return 0
    if webbrowser.open(config['cloud_url']):
        return 0
    try:
        from tkinter import Tk, messagebox
        root = Tk(); root.withdraw()
        messagebox.showerror('时空镜', '无法打开默认浏览器，请访问 ' + config['cloud_url'])
        root.destroy()
    except Exception:
        if sys.stderr:
            print('请访问 ' + config['cloud_url'], file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
