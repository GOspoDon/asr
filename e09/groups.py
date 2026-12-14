"""Predefined diagnostics. No decoder configuration or lexicon tuning."""
from functools import lru_cache
from ruasr.phonetics.g2p import Lexicon, VOWELS
from ruasr.phonetics.g2p_v2 import HOM, SPECIAL, SPELL

# Read the reference texts before viewing any E09 hypotheses. Coherent everyday
# questions/requests with at least five words. This is not a dictation corpus.
SENTENCES = {f"golos-dev-{i:06d}" for i in
             (48,54,89,107,148,161,173,204,275,287,297,325,366,368,508,635,771,787)}
COMMON = set("""а без бы в во вот для до его если еще же за и из или их к как когда где кто
какая какой какие какое почему что сколько ли мне мой мы на не нет но о об он она они от
по под при про с со свою так там ты у уже это я меня тебя вам вас ему ей нам вы все очень
можно нужно есть был была было будут будет быть хочу могу сейчас сегодня завтра каждый
здесь тогда время день год дом человек люди жизнь работа город друг первый другой
большой новый после через только один два три""".split())
# Manually enumerated paradigms. No automated lemmatization or stemming.
FAMILIES = [line.split() for line in """день дня дней дню днем дни дням днями днях
год года лет годы году годом годах
дом дома дому доме домов домом
город города городов городе городам
время времени времен временем времена
человек человека люди людей людям человеку
друг друга друзья друзей другу
жизнь жизни жизнью
рука руки руку рукой руках
работа работу работы работе работой
отель отеля отеле отелей
вещь вещи вещей
телефон телефона телефону телефоне телефоны
магазин магазина магазине магазины
улица улицу улице улицы
вода воды воду водой
новый новая новое новые нового новой новых новом
первый первая первое первые первого первой первых первом
большой большая большое большие большого
какой какая какое какие каких каком какого
один одна одно одного одной
два две двух
я меня мне мной
ты тебя тебе тобой
мы нас нам нами
вы вас вам вами
хочу хочет хотят хотела хотел хотим
могу может могут можешь можем
был была было были
буду будешь будет будем будут
стоит стоят стоил стоила""".splitlines()]
FAMILY = {w:group[0] for group in FAMILIES for w in group}


def changes(old,new):
    if old==new or len(old)!=len(new):
        return None
    diff = [(a,b) for a,b in zip(old,new) if a!=b]
    if all(a+"j"==b or b+"j"==a for a,b in diff):
        return "soft"
    if all(a in VOWELS and b in VOWELS for a,b in diff):
        if all((a,b) in {("o","a"),("e","i"),("a","i")} for a,b in diff):
            return "reduction"
        if all((a,b)==("e","o") for a,b in diff):
            return "yo"


@lru_cache(maxsize=1)
def dictionaries():
    base = Lexicon.load("experiments/E01_lexicon.txt")
    lex = Lexicon.load("experiments/E08/v2.txt")
    if set(base.prons)!=set(lex.prons):
        raise ValueError("unmatched vocabularies")
    variants = {}
    for w,prons in lex.prons.items():
        if w in SPELL or w in SPECIAL:
            continue
        for p in prons:
            kind = changes(base.prons[w][0],p)
            if kind:
                variants.setdefault(w,{}).setdefault(kind,p)
    return base,variants


def groups(word):
    base, variants = dictionaries()
    if word in COMMON:
        yield "common"
    if word in FAMILY:
        yield "forms"
    if word in HOM:
        yield "homographs"
    if word not in base:
        yield "oov"
    else:
        yield "iv"
        yield from variants.get(word,{})
