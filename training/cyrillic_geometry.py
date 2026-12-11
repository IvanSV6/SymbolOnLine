"""Generate Cyrillic strokes and place samples on writing guides.

The hand-drawn centerlines are in writing order, with Y increasing downwards.
Each pair is one (x, y) in hexadecimal grid units. A slash lifts the pen,
spaces mark corners within a stroke, and ~ interpolates a smooth segment.
The two forms are block and connected handwriting, selected by
`style == "cursive"` (False selects the first form). The generator also
produces a semi-print form with rounded corners and different pen habits.
A None template is generated as a smooth parametric oval.
"""

import re
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from math import cos, hypot, pi, sin
from random import Random
from statistics import median
from string import digits

import numpy as np

from alphabets import (
    CYRILLIC_LETTERS,
    CYRILLIC_PAIRS,
    PUNCTUATION,
    UPPERCASE,
    WRITING_GUIDES,
)
from recognizer import guide_features

LETTERS = CYRILLIC_LETTERS

GLYPHS = {
    "А": ("1a428a/2868", "~1a25326175 8a/3868"),
    "Б": ("72121a ~5a79675515", "~82321315371a ~5a79665415"),
    "В": ("1a12 ~52645516 ~5668795a1a", "~1a242252656416 ~5668795a1a"),
    "Г": ("121a/1272", "~826242221314171a"),
    "Д": ("28327378/1b18787b", "~1937226389/0b09797b"),
    "Е": ("72121a7a/1656", "~824223243616 ~3566745a2a1927"),
    "Ё": ("72121a7a/1656/20/60", "~824223243616 ~3566745a2a1927/30/60"),
    "Ж": ("12567a/72561a/424a", "~123456 ~687a/~726453 ~361a/424a"),
    "З": ("~133262744616 ~4675785a2918", "~133261744636 ~5667795a2918"),
    "И": ("121a727a", "~1225192a ~495772 ~66788a9a"),
    "Й": ("121a727a/~204161", "~1225192a ~495772 ~66788a9a/~305171"),
    "К": ("121a/72167a", "~1a2322/~835624 ~456779"),
    "Л": ("1a527a", "~0a1937455262788a"),
    "М": ("1a1248717a", "~0a183324 ~354749 ~685873 ~73888a"),
    "Н": ("121a/727a/1666", "~12332a/~7275799a/~155678"),
    "О": ("~5242231517294a6987857352", "~6262321426385a7a987462"),
    "П": ("1a12727a", "~0a193722 ~526271 ~73889a"),
    "Р": ("1a12 ~52645616", "~1a2522/~12325164563616"),
    "С": ("~7362321416385a79", "~8262321517396a89"),
    "Т": ("1282/424a", "~0232528273/~22321a/~42523a/~62725a"),
    "У": ("~12243657/~8274574638291b", "~1224354657/~927456484a2b0a"),
    "Ф": ("~4424151728496887856444/414a", "~43241517385a7987756443/~5a635242"),
    "Х": ("127a/721a", "~122345687a/~8254251a"),
    "Ц": ("121a7a72/7a7c", "~1224192a ~495772 ~677a7c"),
    "Ч": ("~12141627375776/727a", "~1226284776/~82757a"),
    "Ш": ("121a7a72/424a", "~1224192a ~4946484a ~69677972"),
    "Щ": ("121a7a72/424a/7a7c", "~1224192a ~4946484a ~69677972 ~7a7c"),
    "Ъ": ("12323a ~6a79775535", "~0332323a ~6a89775435"),
    "Ы": ("121a ~4a69574515/828a", "~1224292a ~4969573516/~83777a9a"),
    "Ь": ("121a ~5a79675515", "~1224292a ~5a79665416"),
    "Э": ("~12427284785a2918/3475", "~1332628479582a19/~366677"),
    "Ю": ("121a/1656/~7262524547586a8a9987858372", "~1223292a/1756/~73634345586a8a998573"),
    "Я": ("7a72 ~4233355676/761a", "~9a787442 ~23364776 ~55271a"),
    "а": ("~6464341628395a6964/647a", "~64341517395a6864 ~567a9a"),
    "б": ("~8252332526364768695a3a191726", "~9252332528395a8977543527"),
    "в": ("1a14 ~54655616 ~5668795a1a", "~1827355362422325272a ~4a6968573727"),
    "г": ("141a/1474", "~74644424151527292a3a"),
    "д": ("29347479/0b09798b", "~64341518395a6764 ~5a4d3e2d3b7977"),
    "е": ("~17675644341518295a79", "~17274554341416295a89"),
    "ё": ("~17675644341518295a79/32/62", "~17274554341416295a89/32/62"),
    "ж": ("14477a/74471a/444a", "~14344637291a/~8464554667798a/544a"),
    "з": ("~143464754737 ~4778795a2919", "~143464754737 ~47784c3e2d3b6967"),
    "и": ("141a747a", "~1425192a ~496574 ~687a9a"),
    "й": ("141a747a/~324262", "~1425192a ~496574 ~687a9a/~314262"),
    "к": ("141a/74177a", "~1435292a/~845624 ~456879"),
    "л": ("1a447a", "~0a19364554697a"),
    "м": ("1a1448747a", "~0a192534 ~36494a ~585675 ~788a9a"),
    "н": ("141a/747a/1767", "~1435292a/~74687a9a/~185777"),
    "о": (None, "~64341517395a7987755444"),
    "п": ("1a14747a", "~1935242a ~364775 ~66879a"),
    "р": ("141d/~174474775a29", "~17342b1d 34 ~5474775a2a"),
    "с": ("~7454341518395a79", "~7454341619396a89"),
    "т": ("1484/444a", "~0a24352a ~3747554a ~566784 ~788a9a"),
    "у": ("1649/743c1d", "~1425293a ~596574 ~594d3e1d3b7a"),
    "ф": ("~46342517394a/~46547477795a4a/424d", "~45341418394a/~45547477795a4a/524d"),
    "х": ("147a/741a", "~1426487a/~7445261a"),
    "ц": ("141a7a/747a8a8c", "~1425182a4a6774 ~7567697a8a8c7d6c7b"),
    "ч": ("~14151627375776/747a", "~14152637476774 ~7567797a8a"),
    "ш": ("141a7a74/444a", "~1424192a ~4946484a ~69677974 ~788a"),
    "щ": ("141a7a74/444a/7a7c", "~1424192a ~4946484a ~69677974 ~787c"),
    "ъ": ("14343a ~6a79775535", "~0444363a ~4a79785535"),
    "ы": ("141a/17 ~375758695a3a1a/848a", "~242617192a4a6968573727/~8476787a9a"),
    "ь": ("141a/17 ~375758695a3a1a", "~242617192a4a6968573727"),
    "э": ("~14346476785a2919/3777", "~1434647678593a19/~376777"),
    "ю": ("141a/1757/~74645446586a8a999674", "~1425292a/1857/~74645446586a8a999674"),
    "я": ("7a74 ~4435364777/771a", "~9a787564 ~34364766 ~46271a"),
    "0": ("~52637477695a3a291715243252", "~52423214263a5a79877552"),
    "1": ("23525a", "23525a/3a7a"),
    "2": ("~133262746637 1a7a", "~133262756527 1a ~3a597a"),
    "3": ("~133262744616 ~4676785a2918", "126236 ~5778795a2918"),
    "4": ("621787/626a", "621787/727a"),
    "5": ("721216 ~365677785a2918", "~7212131516 ~365675785a2918"),
    "6": ("~62331316183a6a7977563618", "~72332317193a6a7976553617"),
    "7": ("12823a", "12823a/3666"),
    "8": ("~4263745646332242 ~4657785a29182646", "~72623223344669795a2a192747665472"),
    "9": ("~73522213355773758a5a28", "~635223133557736265492a"),
    ".": ("4a", "4a"),
    ",": ("5a4c", "~5a5b4c"),
    ";": ("45/5a4c", "45/~5a5b4c"),
    ":": ("44/4a", "45/49"),
    "?": ("~13326274664547/4a", "~13326274663747/4a"),
    "!": ("4247/4a", "5247/4a"),
    "'": ("5244", "5244"),
    '"': ("4234/7264", "4234/7264"),
    "(": ("~522436293a5b", "~523416183a5b"),
    ")": ("~225476693a2b", "~224466683a2b"),
    "%": ("821a/~2232341422/~686979878668", "821a/~2232341422/~686979878668"),
    "-": ("2666", "~264666"),
    "@": ("~74543537496a7967 74 ~7a9a/a9 ~b6a38452321416193b8b", "~74443537496a7967 74 ~7a9a ~b8b5a38352321416193b8b"),
    "$": ("~7352321426476878593918/505b", "~7352321426476878593918/504b"),
    "<": ("732679", "732679"),
    ">": ("237629", "237629"),
}

# Alternate handwritten constructions for letters with common changes of ductus.
SEMI_PRINT = {
    "А": "1a42 ~647a/2868",
    "Б": "~722212 1a ~5a79675525",
    "В": "121a/~1252645516 ~5668795a1a",
    "Г": "7212 1a",
    "Д": "~19253252747378/1b18787b",
    "Е": "~72221214181a6a/1656",
    "Ё": "~72221214181a6a/1656/20/60",
    "Ж": "12567a/72561a/~42454a",
    "З": "~133262744636 ~5667795a2918",
    "И": "12 ~13192a 72 7a",
    "Й": "12 ~13192a 72 7a/~204161",
    "Н": "121a/1666 727a",
    "П": "~1a1923226272797a",
    "Р": "~1a2322/~12325164563616",
    "Т": "1282/~42534a",
    "У": "~1223354757/~927457484a2b1a",
    "Ф": "424a/~4424151728496887856444",
    "Ч": "~12142537476776/~7275797a",
    "Ъ": "1232 ~33393a6a79775535",
    "Ы": "~12191a4a69574515/828a",
    "Ь": "~12191a5a79675515",
    "б": "~26364768695a3a191726 ~253453638382",
    "в": "~28365463422325272a ~4a6968573727",
    "г": "7414 1a",
    "д": "1b1979797b/29347479",
    "е": "~17475644341518295a79",
    "ё": "~17475644341518295a79/32/62",
    "з": "~143464754737 ~4778795a2919",
    "и": "14 ~15293a 74 ~757a",
    "й": "14 ~15293a 74 ~757a/~324262",
    "п": "~1a1724346475787a",
    "р": "~1d1514/~175474775a29",
    "т": "1a14747a/444a",
    "у": "~14262849/~7458281d",
    "ф": "424d/~46342517394a ~79775445",
    "ц": "14 ~15191a ~3a5a7a/74 ~75798a 8c",
    "ч": "~14152637476776/~7475787a",
    "ъ": "~1434343a6a79775535",
    "ы": "~1425191a/17 ~375758695a3a1a/~8476798a",
    "ь": "~1425191a/17 ~375758695a3a1a",
    "4": "621797/~72656a",
}


def _interpolate(start, end, before, after, t):
    return tuple(
        b + 0.5 * t * ((c - a) + t * (2 * a - 5 * b + 4 * c - d + t * (3 * b - a - 3 * c + d)))
        for a, b, c, d in zip(before, start, end, after)
    )


def _path(spec, density, rng):
    points = []
    for token in spec.split():
        nodes = [tuple(int(axis, 16) for axis in pair) for pair in re.findall("..", token.lstrip("~"))]
        if points and points[-1] != nodes[0]:
            nodes.insert(0, points[-1])
        elif not points:
            points.append(nodes[0])
        for i, (start, end) in enumerate(pairwise(nodes)):
            count = max(
                1, round(hypot(end[0] - start[0], end[1] - start[1]) * density * rng.uniform(0.72, 1.28))
            )
            before, after = nodes[max(i - 1, 0)], nodes[min(i + 2, len(nodes) - 1)]
            for j in range(1, count + 1):
                t = j / count
                if token.startswith("~"):
                    points.append(_interpolate(start, end, before, after, t))
                else:
                    points.append(tuple(a + (b - a) * t for a, b in zip(start, end)))
    return points


def _oval(density, rng, *, wide):
    radius_x, radius_y = (4.7, 4.35) if wide else (4.4, 4.8)
    count = max(32, round(2 * pi * 4.5 * density * rng.uniform(0.85, 1.15)))
    start = rng.uniform(-pi / 2, -pi / 4)
    angles = [start + 2 * pi * i / count for i in range(count)]
    points = [(6 + radius_x * cos(angle), 8 + radius_y * sin(angle)) for angle in angles]
    return points + points[:1]


def synthetic_strokes(label, style, profile, rng):
    width, height, slant, density, wave, reverse, reorder = profile
    spec = GLYPHS[label][style == "cursive"]
    if style == "semi-print":
        spec = SEMI_PRINT.get(label, spec)
    if label in "Гг" and reorder and style != "cursive":
        spec = GLYPHS[label][0] if style == "semi-print" else SEMI_PRINT[label]
    if spec is None:
        paths = [_oval(density, rng, wide=style == "semi-print")]
    else:
        paths = [_path(stroke, density, rng) for stroke in spec.split("/")]
    if spec is not None and style == "semi-print":
        paths = [
            [
                path[0],
                *[
                    tuple((a + 2 * b + c) / 4 for a, b, c in zip(left, mid, right))
                    for left, mid, right in zip(path, path[1:], path[2:])
                ],
                path[-1],
            ]
            if len(path) > 2
            else path
            for path in paths
        ]
    # Alternate familiar orders for crosses, parallel stems and bowl/stem forms.
    if reorder and label in "ВЕЁЖКНТХШЫЮжкнх" and len(paths) > 1:
        paths[0], paths[1] = paths[1], paths[0]
    if reverse and label in "АИОРТХо0-":
        paths[0].reverse()

    stretch_x = width * rng.uniform(0.93, 1.07)
    stretch_y = height * rng.uniform(0.95, 1.05)
    offset_x, offset_y = rng.uniform(-12, 12), rng.uniform(-8, 8)
    strokes = []
    for path in paths:
        join_x, join_y = rng.uniform(-0.13, 0.13), rng.uniform(-0.13, 0.13)
        phase = rng.uniform(0, 2 * pi)
        vertical_period = 2 * pi if path[0] == path[-1] else pi
        stroke = []
        for i, (x, y) in enumerate(path):
            position = i / max(1, len(path) - 1)
            dx = join_x + wave * sin(phase + 2 * pi * position)
            dy = join_y + wave * sin(phase + vertical_period * position)
            stroke.append(
                (
                    round(150 + offset_x + 14 * (stretch_x * (x + dx) + slant * (8 - y)), 2),
                    round(200 + offset_y + 14 * stretch_y * (y - 10 + dy), 2),
                )
            )
        strokes.append(stroke)
    return strokes


REAL_UJI = "UJI · реальные"
SYNTHETIC = "Синтетика · типографские"
PENDIGITS = "Pendigits · имитация"
MOUSE = "Мышь · реальные"
CASE_VARIANTS = "Синтетика · одинаковый контур двух регистров"
OTHER_CASE = {label: label.swapcase() for label in "".join(CYRILLIC_PAIRS)}

# Vertical extents as fractions of the guide gap, measured from the baseline.
CAP_HEIGHT = 1.20
X_HEIGHT = 0.77
MARK_BOUNDS = {
    ".": (0, 0),
    ",": (-0.18, 0.24),
    ";": (-0.72, 0.24),
    ":": (-0.72, -0.05),
    "?": (-1.20, 0),
    "!": (-1.20, 0),
    "'": (-1.24, -0.82),
    '"': (-1.24, -0.82),
    "(": (-1.24, 0.12),
    ")": (-1.24, 0.12),
    "%": (-1.10, 0),
    "-": (-0.52, -0.46),
    "@": (-1.12, 0.04),
    "$": (-1.30, 0.13),
    "<": (-0.89, -0.09),
    ">": (-0.89, -0.09),
}


def vertical_bounds(label, style):
    if label in PUNCTUATION:
        return MARK_BOUNDS[label]
    if label in UPPERCASE or label in digits:
        return -CAP_HEIGHT, 0.26 if label in "ДЦЩ" else 0
    top = -CAP_HEIGHT if label in "бф" or (label == "в" and style == "cursive") else -X_HEIGHT
    bottom = 0.37 if label in "друфцщ" or (label == "з" and style == "cursive") else 0
    return top, bottom


def calibrate(rows):
    """Estimate placement residuals from UJI train, removing per-class medians."""
    samples = defaultdict(list)
    drift = []
    for row in rows:
        if row.source != "uji":
            continue
        height, bottom = guide_features(row.strokes, WRITING_GUIDES)
        # A tap or a nearly horizontal mark has no meaningful logarithmic height.
        samples[row.label].append((np.log(height) if height >= 0.15 else np.nan, bottom))
        if row.label in "АМНХ":
            points = np.concatenate(row.strokes)
            x, y = points.T
            width = np.ptp(x)
            if width > 0:
                # Both sides of these letters have a stroke ending near the baseline.
                left = y[x <= x.min() + 0.25 * width].max()
                right = y[x >= x.max() - 0.25 * width].max()
                drift.append((right - left) / width)
    if not samples or not drift:
        raise ValueError("Для калибровки нужны обучающие записи UJI с исходными координатами")
    residuals = []
    for group in samples.values():
        heights, bottoms = np.array(group).T
        valid = np.isfinite(heights)
        if valid.any():
            residuals.extend(
                zip(heights[valid] - np.median(heights[valid]), bottoms[valid] - np.median(bottoms))
            )
    # Trim tails so a stray tablet mark cannot dominate the synthetic placement.
    low, high = np.quantile(residuals, [0.05, 0.95], axis=0)
    residuals = np.clip(residuals, low, high)
    centered_drift = np.asarray(drift) - median(drift)
    low, high = np.quantile(centered_drift, [0.05, 0.95])
    return residuals, np.clip(centered_drift, low, high)


def place_on_guides(row, log_height=0, shift=0, tilt=0):
    top, bottom = vertical_bounds(row.label, row.style)
    gap = WRITING_GUIDES[1] - WRITING_GUIDES[0]
    baseline = WRITING_GUIDES[1] + shift * gap
    body = row.strokes
    if row.label in "ЁёЙй":
        count = 2 if row.label in "Ёё" else 1
        body = row.strokes[:-count]
    points = np.concatenate(body)
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    center = points[:, 0].mean()
    size = np.exp(log_height) * gap
    if row.label == "-":
        scale = 0.56 * size / np.ptp(points[:, 0])
    else:
        scale = (bottom - top) * size / (y_max - y_min) if y_max > y_min else 1

    def transform(path):
        return [
            (
                float(center + (x - center) * scale),
                float(baseline + bottom * size + (y - y_max + tilt * (x - center)) * scale),
            )
            for x, y in path
        ]

    placed = [transform(path) for path in body]
    if len(body) != len(row.strokes):
        marks = [transform(path) for path in row.strokes[len(body) :]]
        offset = (
            min(y for path in placed for _, y in path)
            - 0.20 * size
            - max(y for path in marks for _, y in path)
        )
        placed.extend([[(x, y + offset) for x, y in path] for path in marks])
    return replace(row, strokes=placed, guides=WRITING_GUIDES)


def guided_records(rows, mouse, calibration, seed, *, case_variants=False):
    residuals, drift = calibration
    rng = Random(seed)
    profiles = {}
    for row in rows:
        if row.source == "synthetic":
            if row.writer_id not in profiles:
                profile = Random(f"{seed}:{row.writer_id}")
                profiles[row.writer_id] = (profile.choice(residuals), profile.choice(drift))
            placement, tilt = profiles[row.writer_id]
            log_height, shift = 0.45 * placement + 0.89 * rng.choice(residuals)
            tilt = 0.45 * tilt + 0.89 * rng.choice(drift)
            yield SYNTHETIC, place_on_guides(row, log_height, shift, tilt)
            if case_variants and row.label in OTHER_CASE:
                # The same contour can be written at either register's height.
                paired = replace(row, label=OTHER_CASE[row.label])
                yield CASE_VARIANTS, place_on_guides(paired, log_height, shift, tilt)
        elif row.source == "uji":
            yield REAL_UJI, replace(row, guides=WRITING_GUIDES)
        elif row.source == "pendigits":
            # The imported 500-unit box already uses the project's simulated guide coordinates.
            yield PENDIGITS, replace(row, guides=WRITING_GUIDES)
    for row in mouse:
        if row.guides is not None:
            yield MOUSE, row
