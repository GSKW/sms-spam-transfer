"""Загрузка и очистка SMS. Ни текст, ни реквизиты отправителей не записываются в результаты."""

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SOURCES = {
    "uci.zip": (
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    ),
    "exais.zip": (
        "https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/"
        "228408132fe5ab4edd884e8111c693bc1eabe385/ExAIS_SMS%20Spam%20Dataset.zip",
        "5911f5bb8ec6a6bf29068de1a44f27cad660d2334a446f2e3cf11220d8bdf222",
    ),
}


def get_archive(name, offline=False):
    """Загружаем один раз и проверяем SHA-256 перед каждым чтением."""
    path = DATA / name
    url, digest = SOURCES[name]
    if path.exists():
        content = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Нет {path}. Запустите сначала без --offline.")
    else:
        with urlopen(url, timeout=60) as response:
            content = response.read(10_000_000)
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"{name}: контрольная сумма не совпала. Проверьте версию архива.")
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        path.write_bytes(content)
    return path


def normalize(text):
    return " ".join(text.casefold().split())


def template(text):
    """Одинаковый шаблон остаётся в одной части. Цифры в самом тексте не трогаем."""
    return re.sub(r"\d+", "0", text)


def clean(rows, excluded=frozenset()):
    labels = defaultdict(set)
    for text, label in rows:
        if label.lower() not in ("ham", "spam"):
            raise ValueError("Неизвестный класс в архиве")
        labels[normalize(text)].add(int(label.lower() == "spam"))
    unique = [(s, min(ys)) for s, ys in labels.items() if s and len(ys) == 1]
    records = sorted((s, y) for s, y in unique if template(s) not in excluded)
    counts = Counter(y for _, y in records)
    audit = dict(
        selected=len(rows), distinct=len(labels), unambiguous=len(unique),
        common_templates_removed=len(unique) - len(records), kept=len(records),
        ham=counts[0], spam=counts[1], templates=len({template(s) for s, _ in records}),
    )
    return records, audit


def load(offline=False):
    with ZipFile(get_archive("uci.zip", offline)) as archive:
        lines = archive.read("SMSSpamCollection").decode("utf-8").split("\n")
        rows = [(s, y) for y, s in (line.split("\t", 1) for line in lines if line)]
    uci, audit_a = clean(rows)
    audit_a["raw"] = len(rows)

    incoming = []
    owners = defaultdict(set)
    total = 0
    with ZipFile(get_archive("exais.zip", offline)) as archive:
        for name in archive.namelist():
            user = int(re.search(r"(\d+)\.csv$", name)[1])
            data = archive.read(name).decode("cp1252", errors="replace")
            # Заголовков нет. Текст может быть разбит на несколько столбцов.
            for row in csv.reader(io.StringIO(data)):
                total += 1
                if row[1].lower() == "receive":
                    text = ",".join(row[7:]).rstrip(",")
                    incoming.append((text, row[6]))
                    owners[normalize(text)].add(user)
    exais, audit_b = clean(incoming, {template(s) for s, _ in uci})
    audit_b["raw"] = total
    return uci, exais, owners, {"UCI": audit_a, "ExAIS": audit_b}
