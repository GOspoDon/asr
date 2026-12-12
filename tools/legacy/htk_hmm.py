"""Акустическая модель в текстовом формате HTK (файл hmmdefs / MMF, ASCII).

Для каждой фонемы — HMM с 5 состояниями (1-е и 5-е непоглощающие, 2–4 излучающие), слева направо:

    ~o <VecSize> 39 <MFCC_0_D_A_Z>
    ~h "a"
    <BeginHMM>
      <NumStates> 5
      <State> 2 <NumMixes> 4
        <Mixture> 1 0.25   <Mean> 39  ...   <Variance> 39  ...   <GConst> 83.2
        ...
      <State> 3 ...   <State> 4 ...
      <TransP> 5   (матрица 5x5)
    <EndHMM>

GConst = D*ln(2π) + Σ ln σ²  (как в HTK). Поддерживается только эта топология (без пропусков состояний и
без общих макросов ~s/~m/~t); для таких файлов выдаётся понятная ошибка.
"""
from __future__ import annotations

import numpy as np

from tools.legacy.htk_features import KIND_NAME

N_EMIT = 3


def write_hmmdefs(path: str, phones, weights, means, vars_, trans_self, kind_name: str = KIND_NAME) -> None:
    S, M, D = means.shape
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"~o <VecSize> {D} <{kind_name}>\n")
        for p, name in enumerate(phones):
            f.write(f'~h "{name}"\n<BeginHMM>\n  <NumStates> {N_EMIT + 2}\n')
            for k in range(N_EMIT):
                s = p * N_EMIT + k
                f.write(f"  <State> {k + 2} <NumMixes> {M}\n")
                for m in range(M):
                    gconst = D * np.log(2 * np.pi) + np.log(vars_[s, m]).sum()
                    f.write(f"    <Mixture> {m + 1} {weights[s, m]:.9g}\n      <Mean> {D}\n       ")
                    f.write(" ".join(f"{v:.9g}" for v in means[s, m]))
                    f.write(f"\n      <Variance> {D}\n       ")
                    f.write(" ".join(f"{v:.9g}" for v in vars_[s, m]))
                    f.write(f"\n      <GConst> {gconst:.9g}\n")
            T = np.zeros((N_EMIT + 2, N_EMIT + 2))
            T[0, 1] = 1.0
            for k in range(N_EMIT):
                a = float(trans_self[p * N_EMIT + k])
                T[k + 1, k + 1], T[k + 1, k + 2] = a, 1.0 - a
            f.write(f"  <TransP> {N_EMIT + 2}\n")
            for row in T:
                f.write("   " + " ".join(f"{v:.9g}" for v in row) + "\n")
            f.write("<EndHMM>\n")


def read_hmmdefs(path: str):
    """-> (phones, weights (S,M), means (S,M,D), vars (S,M,D), trans_self (S,), kind_name)."""
    with open(path, "r", encoding="utf-8") as f:
        tok = f.read().split()
    i, n = 0, len(tok)
    kind = KIND_NAME
    dim = None
    phones, W, MU, VR, TS = [], [], [], [], []
    num = lambda: float(tok[i])
    while i < n:
        t = tok[i]
        if t == "~o":
            i += 1
            while i < n and tok[i].startswith("<"):
                if tok[i] == "<VecSize>":
                    dim = int(tok[i + 1]); i += 2
                elif tok[i] == "<StreamInfo>":
                    i += 2 + int(tok[i + 1])
                else:
                    kind = tok[i].strip("<>"); i += 1
        elif t == "~h":
            name = tok[i + 1].strip('"')
            i += 2
            states, trans, n_states = {}, None, None
            while tok[i] != "<EndHMM>":
                t = tok[i]
                if t == "<BeginHMM>":
                    i += 1
                elif t == "<NumStates>":
                    n_states = int(tok[i + 1]); i += 2
                    if n_states != N_EMIT + 2:
                        raise ValueError(f"{name}: {n_states} состояний; поддерживается только {N_EMIT + 2} (3 излучающих)")
                elif t == "<State>":
                    idx = int(tok[i + 1]); i += 2
                    mixes = []
                    states[idx] = mixes
                    if tok[i] == "<NumMixes>":
                        i += 2
                elif t == "<StreamInfo>":
                    i += 2 + int(tok[i + 1])
                elif t == "<Mixture>":
                    mixes.append({"w": float(tok[i + 2])}); i += 3
                elif t in ("<Mean>", "<Variance>"):
                    d = int(tok[i + 1])
                    vals = np.array(tok[i + 2:i + 2 + d], dtype=float)
                    if not mixes:                                    # одна смесь без тега <Mixture>
                        mixes.append({"w": 1.0})
                    mixes[-1]["mean" if t == "<Mean>" else "var"] = vals
                    i += 2 + d
                elif t == "<GConst>":
                    i += 2
                elif t == "<TransP>":
                    d = int(tok[i + 1])
                    trans = np.array(tok[i + 2:i + 2 + d * d], dtype=float).reshape(d, d)
                    i += 2 + d * d
                elif t.startswith("~"):
                    raise ValueError(f"{name}: макрос {t} не поддерживается (нужны определения HMM без общих ~s/~m/~t)")
                else:
                    raise ValueError(f"{name}: неожиданный токен {t}")
            i += 1
            if trans is None or sorted(states) != [2, 3, 4]:
                raise ValueError(f"{name}: ожидались состояния 2,3,4 и <TransP>")
            for r in range(N_EMIT + 2):                              # проверка топологии «слева направо без пропусков»
                for c in range(N_EMIT + 2):
                    if trans[r, c] > 1e-9 and c not in (r, r + 1):
                        raise ValueError(f"{name}: переход {r + 1}->{c + 1} (пропуск состояний) не поддерживается")
            phones.append(name)
            for k in range(N_EMIT):
                ms = states[k + 2]
                W.append([m["w"] for m in ms])
                MU.append([m["mean"] for m in ms])
                VR.append([m["var"] for m in ms])
                TS.append(trans[k + 1, k + 1])
        else:
            i += 1
    if not phones:
        raise ValueError(f"{path}: не найдено ни одного ~h")
    M = {len(w) for w in W}
    if len(M) != 1:
        raise ValueError("разное число гауссиан в состояниях не поддерживается")
    return (phones, np.array(W), np.array(MU), np.array(VR), np.array(TS), kind)
