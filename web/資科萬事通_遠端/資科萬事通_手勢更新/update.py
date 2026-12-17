"""Update only the five known gesture files in the standalone site. Python 3.10+."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
VERSIONS = {
  "01_網站前端/src/components/Avatar/AvatarScene.tsx": [
    "b8775684dce61abb4f30636f0837a7f1b20d4e3da5280824a4e0bf5e5d68e825",
    "d2c7adc85b0d7c9110793d66c1dd25c3068b6366a0c45905626ee7aa1eb71129"
  ],
  "01_網站前端/src/config/gestures.ts": [
    "24f72d69f62b206675036f2c2e26cc4f2a4a93ebaa3676fa5518233de88f9dc2",
    "d04c630629ccc0829a94e7e5942abda60049913f0269cf7907d1f66675f8d5ca"
  ],
  "01_網站前端/src/lib/characterGestures.ts": [
    "19ae58cfafcc088e25a1e562e17ab7813d16caf6e0ba9da6332474c3745d4303",
    "1b45368748e51cda977310f97375121ef5607fdd3cd865c37b14ecd363e18ee8"
  ],
  "01_網站前端/src/lib/characterScene.ts": [
    "1c4b50ac5c3fafd7d5bf0820dcde679f3329f3be2476b7fa0db86e20a3dad777",
    "a0c0894c3dd70dd4e9d6bc5ec9234009c6f266e222f56b81ec8b8e9275f4e8c9"
  ],
  "01_網站前端/web/app.js": [
    "c2eb7ae5bf25f54e7dc27cd63ef6db3934c756214f222bd11c9f8381879a8c92",
    "b4c2577152548608e1002137402f616857e32a05f918b92a567177e1b75abc81"
  ]
}


def digest(data):
    return sha256(data).hexdigest()


def replace_file(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def install(site):
    site = site.resolve()
    if not (site / "server.py").is_file() or not (site / "01_網站前端/web/index.html").is_file():
        raise RuntimeError("找不到網站。請把整個手勢更新資料夾放在「啟動網站.cmd」旁邊，再執行一次。")
    print("網站資料夾", site)
    original, pending = {}, {}
    with ZipFile(HERE / "files.zip") as z:
        if not VERSIONS or z.namelist() != list(VERSIONS):
            raise RuntimeError("更新檔不完整，請重新複製整個更新資料夾。")
        for rel, (before, after) in VERSIONS.items():
            f = site / rel
            if f.resolve() != f or not f.is_file():
                raise RuntimeError(f"找不到原版檔案或路徑不符，未更新 {rel}")
            new = z.read(rel)
            if digest(new) != after:
                raise RuntimeError(f"更新檔驗證失敗，未更新 {rel}")
            old = f.read_bytes()
            if digest(old) == after:
                continue
            if digest(old) != before:
                raise RuntimeError(f"檔案與原版不同，已保留現有版本，未更新 {rel}")
            original[rel], pending[rel] = old, new
    if not pending:
        print("已是這版手勢，無需重複更新。")
        return
    backup = site / datetime.now().strftime("手勢更新前_%Y%m%d_%H%M%S_%f.zip")
    with ZipFile(backup, "x", ZIP_DEFLATED) as z:
        for rel, data in original.items():
            z.writestr(rel, data)
    with ZipFile(backup) as z:
        if any(z.read(rel) != data for rel, data in original.items()):
            raise RuntimeError("備份驗證失敗，未更新。")
    print("已驗證備份", backup.name)
    written = []
    try:
        for rel, data in pending.items():
            f = site / rel
            if f.read_bytes() != original[rel]:
                raise RuntimeError(f"檔案剛被修改，停止更新 {rel}")
            replace_file(f, data)
            written.append(rel)
            if f.read_bytes() != data:
                raise RuntimeError(f"寫入後驗證失敗 {rel}")
    except Exception:
        for rel in reversed(written):
            replace_file(site / rel, original[rel])
        raise
    print("手勢更新完成，已驗證", len(written), "個前端檔案。")


if __name__ == "__main__":
    try:
        root = HERE.parent
        if not (root / "啟動網站.cmd").is_file():
            root = root / "資科萬事通_遠端"
        install(root)
    except Exception as exc:
        print("未能完成更新。", exc)
        raise SystemExit(1)
    print("請在網站按 Ctrl + F5，打開鍵盤圖示 → 人物動作預覽。")
    print("按「說話手勢」即可預覽。要讓純字幕回答也比手勢，將「回答手勢」設為「開啟」。")
