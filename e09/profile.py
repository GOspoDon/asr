"""Transparent lexical markers, not inferred intent classes. Train/dev only."""
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from e05.common import dump

ROOT = Path("experiments/E09")
MARKERS = {
    "media": "фильм фильма фильмом фильме фильмы фильмов кино сериал сериала сериалы серию серии серия сезон сезона сезонов эпизод эпизода канал канале канала мультик мультфильм музыка музыку песня песню песни матч эфир ютуб видео",
    "finance": "банк банка сбербанк банке карта карту карты карточку счет счета баланс пополнить перевод перевести рубль рубля рублей доллар доллара долларов евро курс обмена валют валюты",
    "shopping": "заказ закажи заказать купить доставка доставку доставкой магазин магазине магазина корзину корзине товар товара продуктов продукты килограмм грамм граммов литр литра литров",
    "travel": "отель отеле отеля гостинице гостиница гостиницы билет билеты поезд поезда самолет самолета аэропорт такси маршрут автобус автобуса",
    "home": "свет лампу лампа освещение яркость будильник таймер розетку чайник шторы температуру кондиционер подсветку",
    "question": "где когда почему зачем как сколько кто какой какая какие какое можно ли",
    "request": "включи включить включай найди найти покажи покажите показывай поставь поставьте открой расскажи скажи закажи запусти выключи сделай переведи пополни подскажи",
}
INDEX = {}
for group, tokens in MARKERS.items():
    for w in tokens.split():
        INDEX.setdefault(w,set()).add(group)
NUMBERS = set("ноль один одна два две три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысяч плюс".split())


def tags(words):
    result = set()
    for w in words:
        if w in INDEX:
            result.update(INDEX[w])
    if sum(w in NUMBERS for w in words)*2 >= len(words):
        result.add("numeric")
    if len(words)>=8 and not result.intersection(("numeric","request","media")):
        result.add("long_filtered")
    return result


def profile(folder):
    hist = {}
    counts = {}
    with (folder/"text").open(encoding="utf8") as lines:
        def update(key,words,t):
            hist.setdefault(key,Counter())[len(words)] += 1
            c = counts.setdefault(key,Counter())
            c.update(t)
            c["words"] += len(words)
            c["rows"] += 1
        if not (folder/"metadata.tsv").exists():
            for line in lines:
                words = line.split()[1:]
                update("all",words,tags(words))
        else:
            with (folder/"metadata.tsv").open(encoding="utf8") as meta:
                next(meta)
                for line,m in zip_longest(lines,meta):
                    uid, *words = line.split()
                    key,_,condition,_ = m.rstrip("\n").split("\t")
                    if key!=uid or not words:
                        raise ValueError(uid)
                    t = tags(words)
                    update("all",words,t)
                    update(condition,words,t)
    for k,c in counts.items():
        c["short"] = sum(n for length,n in hist[k].items() if length<=3)
        c["long"] = sum(n for length,n in hist[k].items() if length>=8)
        c["very_long"] = sum(n for length,n in hist[k].items() if length>=15)
    return counts


if __name__=="__main__":
    result = {k:profile(Path("data")/k) for k in ("train","dev","golos_full/100","golos_full/train")}
    dump(result,ROOT/"profile.json")
    for k,v in result.items():
        for label,c in v.items():
            print(k,label,c["rows"],round(c["words"]/c["rows"],2),
                  *[f"{100*c[tag]/c['rows']:.1f}" for tag in
                    ("short","long","very_long",*MARKERS,"numeric","long_filtered")])
