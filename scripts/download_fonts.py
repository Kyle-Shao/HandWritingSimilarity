"""Download open-license (OFL) handwriting-style fonts from the Google Fonts repo.

These fonts act as extra "pseudo-writers" for calibrating the similarity
threshold, complementing the fonts already installed on this machine.

Usage:  python3 scripts/download_fonts.py
"""
import os
import ssl
import sys
import urllib.request

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # fall back to system certs
    SSL_CTX = ssl.create_default_context()

BASE = "https://raw.githubusercontent.com/google/fonts/main"

# (repo path, target filename, scripts covered)
FONTS = [
    # --- Latin / French (accented) / mostly also Cyrillic ---
    ("ofl/caveat/Caveat%5Bwght%5D.ttf", "Caveat.ttf", "latin,cyrillic"),
    ("ofl/pacifico/Pacifico-Regular.ttf", "Pacifico.ttf", "latin,cyrillic"),
    ("ofl/dancingscript/DancingScript%5Bwght%5D.ttf", "DancingScript.ttf", "latin"),
    ("ofl/indieflower/IndieFlower-Regular.ttf", "IndieFlower.ttf", "latin"),
    ("ofl/greatvibes/GreatVibes-Regular.ttf", "GreatVibes.ttf", "latin"),
    ("ofl/kalam/Kalam-Regular.ttf", "Kalam.ttf", "latin"),
    ("ofl/patrickhand/PatrickHand-Regular.ttf", "PatrickHand.ttf", "latin"),
    ("ofl/sacramento/Sacramento-Regular.ttf", "Sacramento.ttf", "latin"),
    ("ofl/shadowsintolight/ShadowsIntoLight.ttf", "ShadowsIntoLight.ttf", "latin"),
    ("ofl/gochihand/GochiHand-Regular.ttf", "GochiHand.ttf", "latin"),
    # --- Cyrillic (Russian) handwriting ---
    ("ofl/marckscript/MarckScript-Regular.ttf", "MarckScript.ttf", "cyrillic,latin"),
    ("ofl/badscript/BadScript-Regular.ttf", "BadScript.ttf", "cyrillic,latin"),
    ("ofl/neucha/Neucha.ttf", "Neucha.ttf", "cyrillic,latin"),
    # --- Chinese handwriting ---
    ("ofl/longcang/LongCang-Regular.ttf", "LongCang.ttf", "cjk"),
    ("ofl/liujianmaocao/LiuJianMaoCao-Regular.ttf", "LiuJianMaoCao.ttf", "cjk"),
    ("ofl/zhimangxing/ZhiMangXing-Regular.ttf", "ZhiMangXing.ttf", "cjk"),
    ("ofl/mashanzheng/MaShanZheng-Regular.ttf", "MaShanZheng.ttf", "cjk"),
    ("ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf", "ZCOOLKuaiLe.ttf", "cjk"),
    ("ofl/zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf", "ZCOOLXiaoWei.ttf", "cjk"),
    ("ofl/zcoolqingkehuangyou/ZCOOLQingKeHuangYou-Regular.ttf", "ZCOOLQingKeHuangYou.ttf", "cjk"),
    # --- Japanese handwriting ---
    ("ofl/yomogi/Yomogi-Regular.ttf", "Yomogi.ttf", "cjk,hiragana"),
    ("ofl/zenkurenaido/ZenKurenaido-Regular.ttf", "ZenKurenaido.ttf", "cjk,hiragana"),
    ("ofl/yujisyuku/YujiSyuku-Regular.ttf", "YujiSyuku.ttf", "cjk,hiragana"),
    ("ofl/yujiboku/YujiBoku-Regular.ttf", "YujiBoku.ttf", "cjk,hiragana"),
    ("ofl/kleeone/KleeOne-Regular.ttf", "KleeOne.ttf", "cjk,hiragana"),
    ("ofl/hachimarupop/HachiMaruPop-Regular.ttf", "HachiMaruPop.ttf", "cjk,hiragana"),
    # --- Korean handwriting ---
    ("ofl/nanumpenscript/NanumPenScript-Regular.ttf", "NanumPenScript.ttf", "hangul"),
    ("ofl/gaegu/Gaegu-Regular.ttf", "Gaegu.ttf", "hangul"),
    ("ofl/himelody/HiMelody-Regular.ttf", "HiMelody.ttf", "hangul"),
    ("ofl/eastseadokdo/EastSeaDokdo-Regular.ttf", "EastSeaDokdo.ttf", "hangul"),
    ("ofl/gamjaflower/GamjaFlower-Regular.ttf", "GamjaFlower.ttf", "hangul"),
    ("ofl/poorstory/PoorStory-Regular.ttf", "PoorStory.ttf", "hangul"),
    # --- Arabic ---
    ("ofl/arefruqaa/ArefRuqaa-Regular.ttf", "ArefRuqaa.ttf", "arabic"),
    ("ofl/scheherazadenew/ScheherazadeNew-Regular.ttf", "ScheherazadeNew.ttf", "arabic"),
]

DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "fonts", "downloaded")


def main():
    os.makedirs(DEST, exist_ok=True)
    ok, failed = 0, []
    for path, fname, scripts in FONTS:
        target = os.path.join(DEST, fname)
        if os.path.exists(target) and os.path.getsize(target) > 10000:
            ok += 1
            continue
        url = f"{BASE}/{path}"
        try:
            with urllib.request.urlopen(url, context=SSL_CTX, timeout=60) as resp:
                with open(target, "wb") as f:
                    f.write(resp.read())
            size = os.path.getsize(target)
            if size < 10000:
                raise IOError(f"file too small ({size} bytes)")
            print(f"  ok  {fname:28s} {size//1024:5d} KB  [{scripts}]")
            ok += 1
        except Exception as e:
            failed.append(fname)
            print(f"FAIL  {fname}: {e}", file=sys.stderr)
            if os.path.exists(target):
                os.remove(target)
    print(f"\n{ok}/{len(FONTS)} fonts available in {DEST}")
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
