"""Text corpora used to render pseudo-writer samples.

Different samples of the same pseudo-writer use *different* text so the
calibration learns text-independent style similarity.
"""
import random

CORPORA: dict[str, list[str]] = {
    "latin": (
        "the quick brown fox jumps over a lazy dog while morning light "
        "spreads across quiet fields and children walk slowly to school "
        "carrying heavy bags full of books pencils and small dreams "
        "il était une fois dans une ville lointaine un vieux boulanger "
        "qui préparait chaque matin des baguettes dorées et des croissants "
        "chauds pour les habitants du quartier près de la rivière "
        "history shows that simple habits repeated daily shape character "
        "far more than rare grand gestures ever could remember to write "
        "clearly and briefly whenever possible since readers value time"
    ).split(),
    "cyrillic": (
        "в начале зимы над рекой поднимается лёгкий туман и старый город "
        "медленно просыпается под звон трамваев дети спешат в школу мимо "
        "булочной где пахнет свежим хлебом и корицей каждое утро писатель "
        "садился за стол у окна и выводил ровные строки чернилами на "
        "плотной бумаге привычка писать письма от руки сохраняет тепло "
        "человеческого общения которое трудно передать иначе весной сад "
        "наполняется голосами птиц и запахом сирени а вечером тихо идёт "
        "дождь по крышам домов"
    ).split(),
    "cjk": list(
        "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少白日依山尽黄河入海流欲穷千里目更上一层楼"
        "书法是中国传统文化的重要组成部分每个人的笔迹都有独特的风格特征包括笔画的粗细倾斜"
        "角度连笔习惯以及字形的高矮胖瘦等通过分析这些特征可以判断两段文字是否出自同一人之手"
        "清晨的阳光洒在安静的街道上人们开始了一天的生活孩子们背着书包走向学校老人在公园里"
        "打太极拳茶馆里飘出阵阵清香生活平凡而美好"
    ),
    "hiragana": list(
        "はるのひかりがまどからさしこみことりのこえがきこえるあさのじかんは"
        "しずかでおだやかだわたしはまいにちにっきをかくしゅうかんがある"
        "てがきのもじにはそのひとらしさがあらわれるといわれている"
        "やまのうえからみるけしきはとてもうつくしいかぜがそよそよとふいている"
    ),
    "japanese": list(
        "春の朝は静かで穏やかだ毎日日記を書く習慣がある手書きの文字には人柄が表れる"
        "山の上から見る景色は美しい風が吹いている書道は日本の伝統文化の一つである"
        "文字の形や筆の運びには個性が宿ると言われている"
    ),
    "hangul": (
        "아침 햇살이 창문으로 들어오고 새소리가 들린다 손으로 쓴 글씨에는 "
        "그 사람만의 개성이 담겨 있다 매일 일기를 쓰는 습관은 마음을 차분하게 "
        "한다 봄바람이 불어오면 꽃잎이 흩날리고 거리는 활기로 가득 찬다 "
        "글씨체의 기울기와 획의 굵기 그리고 글자의 모양은 사람마다 다르다 "
        "오래된 골목길을 걸으며 따뜻한 차 한 잔을 마시는 저녁이 좋다"
    ).split(),
    "arabic": (
        "في الصباح الباكر تشرق الشمس على المدينة الهادئة ويبدأ الناس يومهم "
        "بنشاط الخط العربي فن جميل يعكس شخصية الكاتب لكل انسان اسلوب مميز "
        "في الكتابة يظهر في ميل الحروف وسمكها القراءة والكتابة من اهم "
        "المهارات التي يتعلمها الانسان في حياته"
    ).split(),
}


def random_text(script: str, rng: random.Random,
                n_lines: int = 4, line_len: tuple[int, int] = (5, 9)) -> str:
    """Random multi-line text chunk for a script.

    For word-based scripts units are words; for CJK-like scripts units are
    characters (line_len is then scaled up).
    """
    units = CORPORA[script]
    char_based = script in ("cjk", "hiragana", "japanese")
    lines = []
    for _ in range(n_lines):
        k = rng.randint(*line_len)
        if char_based:
            k = rng.randint(8, 14)
        start = rng.randrange(max(1, len(units) - k))
        chunk = units[start:start + k]
        sep = "" if char_based else " "
        lines.append(sep.join(chunk))
    return "\n".join(lines)
