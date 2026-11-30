"""Select one fusion weight for both guide settings on UJI training writers."""
import argparse
from collections import Counter

import numpy as np

from hybrid import combine
from recognizer import SYMBOLS, WRITING_GUIDES, Recognizer
from training.uji import writer_records
from trajectory import TrajectoryRecognizer


def tune(archive):
    rows = list(writer_records(archive, "trn"))
    writers = sorted({writer for writer, _, _ in rows})
    validation = set(np.random.default_rng(189).choice(writers, 8, replace=False))
    image, trajectory = Recognizer(), TrajectoryRecognizer()
    counts = Counter()
    weights = [i / 10 for i in range(1, 10)]
    for writer, label, strokes in rows:
        if writer not in validation or label not in SYMBOLS:
            continue
        for guides in (None, WRITING_GUIDES):
            a = image.predict_probabilities(strokes, guides=guides)
            b = trajectory.predict_probabilities(strokes, guides=guides)
            for weight in weights:
                probs = combine(a, b, weight)
                counts[weight] += max(probs, key=probs.get) == label
    print(sorted(counts.items()))
    print("Selected trajectory weight:", max(weights, key=counts.get))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    tune(parser.parse_args().archive)
