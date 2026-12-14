"""Generate the anonymized Markdown tables from a complete local run."""
import json
from .run import ROOT, SETS


def pct(x):
    return f"{x:.2f}".replace(".", ",")


def accuracy(group):
    correct, total = group
    return pct(100*correct/total) if total else "—"


def table(headers, rows):
    print("|"+"|".join(headers.split(";"))+"|")
    print("|---|"+"---:|"*headers.count(";"))
    for row in rows:
        print("|"+"|".join(map(str,row))+"|")
    print()


def main():
    report = json.loads((ROOT/"report.json").read_text(encoding="utf8"))
    names = sorted(report, key=lambda n:(int(n.split("-")[1]), ["base","text","mix"].index(n.split("-")[0])))
    for ds in SETS:
        if ds not in report[names[0]]["scores"]:
            continue
        first = report[names[0]]["scores"][ds]
        print(f"### {ds}\n")
        print(f'{first["N"]} слов, {pct(first["audio"])} с. Общие слова и словоформы представлены '
              f'{first["common"][1]} и {first["forms"][1]} токенами. Общий расчёт PPL включает {first["count"]} позиций.\n')
        rows = []
        for n in names:
            r = report[n]["scores"][ds]
            local = "—" if n.startswith("base") and not n.endswith("44537") else round(r["local"],1)
            rows.append([n, r["oov"], pct(r["ppl"]), str(local).replace(".",","), pct(r["wer"]), pct(r["cer"]),
                         r["S"],r["D"],r["I"],accuracy(r["common"]),accuracy(r["forms"]),
                         "/".join(map(str,r["added"])) if r["added"][1] else "-",
                         f'{r["rtf"]:.3f}'.replace(".",","),pct(r["final_ms"]),r["failed"]])
        table("Вариант;OOV;PPL₀;PPLᵥ;WER;CER;S;D;I;Общие;Формы;New;RTF;Конец;Сбои",rows)
    print("### dev_general по заданиям\n")
    groups = report[names[0]]["categories"]
    keys = [k for k in ["word","forms","sentence","paragraph","free","read"] if k in groups]
    if keys:
        table("WER;"+";".join(f'{k} ({groups[k]["N"]})' for k in keys),
              ([n, *[pct(report[n]["categories"][k]["wer"]) for k in keys]] for n in names))
    print("### Загрузка и граф\n")
    rows = []
    for n in names:
        arm = report[n]
        r = arm["meta"]
        latency = json.loads((ROOT/(n+".latency.json")).read_text(encoding="utf8"))
        times = latency["milliseconds"]
        rows.append([n, r["nodes"],pct(r["load"]),pct(r["graph"]),pct(r["init"]),round(arm["rss"]/2**20),
                     pct(arm["scores"]["dev"]["block_ms"]), latency["visible"],
                     round(times[0][1]) if times else "-", round(times[1][1]) if times else "-"])
    table("Вариант;Узлы;Загрузка, с;Граф, с;Инициализация, с;Пик, МиБ;Блок p95, мс;Partial N;Первый p50, мс;Первый p95, мс",rows)


if __name__ == "__main__":
    main()
