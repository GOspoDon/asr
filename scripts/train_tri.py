"""Within-word tied GMM-HMM training from immutable Golos mono artifacts."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recipe import recipe, configure_threads
if __name__ == "__main__" and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    configure_threads(recipe(sys.argv[1], tri=True))

import numpy as np
from ruasr.storage.alignment import read_alignment

from ruasr.clustering.statistics import accumulate, state_runs
from ruasr.clustering.tree import build_tree, ContextTree
from ruasr.clustering.tying import initialize
from ruasr.config import TrainConfig, digest, load_json
from ruasr.data.kaldi import load_data_dir
from ruasr.evaluation.conditional import compare
from ruasr.phonetics.context import encode_words, expand_words, isolated
from ruasr.phonetics.g2p import Lexicon, normalize_text
from ruasr.phonetics.questions import questions
from ruasr.storage.acoustic_io import load_acoustic
from ruasr.storage.experiment import Experiment, checksum, identity, peak_rss
from ruasr.storage.feature_store import FeatureStore
from ruasr.storage.manifest import frontend
from ruasr.storage.triphone import (alignment_index, atomic_json, load_moments, load_tied,
                                      save_moments, save_tied)
from ruasr.training.trainer import train_acoustic, frame_alignments

STAGES = "check expand stats tree init em align save pack evaluate".split()


def inputs(base, model_dir, data, feats, training_lexicon=None, trust_cache=False):
    meta = load_json(base / "config.json")
    mono, cfg, prior, _ = load_acoustic(model_dir)
    last = base / "checkpoints" / f"{sum(meta['training']['iters']):05d}"
    acoustic = checksum(model_dir / "acoustic.npz")
    rows = load_data_dir(data, need_text=True)
    store = FeatureStore.for_rows(feats, rows, cfg, trust_cache)
    source = store.source
    lex = training_lexicon or model_dir / "lexicon.txt"
    ident = identity(data, feats, lex, source, mono.phones, False, trust_cache=trust_cache)
    n = len(mono.phones)
    if (ident != meta["source"] or frontend(cfg, prior) != meta["frontend"]
            or not np.array_equal(prior, store.prior) or len(store.refs) != len(rows)
            or acoustic != checksum(last / "acoustic.npz")
            or not np.array_equal(mono.contexts, [isolated(i) for i in range(n)])
            or not np.array_equal(mono.bank.transition_ids, np.arange(n))):
        raise ValueError("incompatible monophone artifacts")
    paths, alignment_hash = alignment_index(base / "alignments", rows, store.refs)
    report = base / "alignment_stats.json"
    if report.exists() and load_json(report).get("alignment_sha256", alignment_hash) != alignment_hash:
        raise ValueError("changed mono alignment shards")
    ident.update(alignments=alignment_hash, acoustic=acoustic, frontend=digest(meta["frontend"]),
                 mode="within-word", boundary=-1)
    return rows, store, paths, mono, Lexicon.load(lex), ident, meta["training"]["sil_prob"]


def expand(rows, store, paths, mono, lexicon):
    symbols = mono.phone_to_id
    silence = isolated(mono.sil_id)
    inventory = {silence}
    expanded = {}
    for u in rows:
        for w,v in lexicon.selected(u.id,normalize_text(u.text)):
            if (w,v) not in expanded:
                phones = [symbols[p] for p in lexicon.prons[w][v]]
                expanded[w,v] = expand_words([phones], mono.sil_id)[0]
                inventory.update(expanded[w,v])
    ordered = sorted(inventory)
    ids = {c: i for i, c in enumerate(ordered)}
    codes = {w: encode_words([ctx], ids)[0] for w, ctx in expanded.items()}
    records = [(u.id, store.refs[u.id], paths[u.id], [codes[k] for k in lexicon.selected(u.id,normalize_text(u.text))])
               for u in rows]
    return np.array(ordered, np.int32), records, ids[silence]


def diagnostics(model, tree, stats, fallback, records):
    mapping = model.bank.pdf_ids
    counts = np.bincount(mapping.ravel(), minlength=len(model.weights))
    nodes = tree["nodes"]
    occ = records[-1]["occupancy"]
    return dict(observed_triphones=int((stats.occ.sum(1) > 0).sum()) - 1,
                hmms=len(mapping), pdf=len(counts), matrices=len(model.bank.transitions),
                state_references=mapping.size, shared_pdfs=int((counts > 1).sum()),
                states_using_shared_pdfs=int(counts[counts > 1].sum()),
                saved_state_parameters=int(mapping.size - (counts > 0).sum()),
                gaussian_components=model.weights.size, fallback_pdfs=fallback,
                occupancy=occ, occupancy_percentiles_0_10_50_90_100=np.percentile(occ, [0,10,50,90,100]).tolist(),
                leaf_depths=[n["depth"] for n in nodes if "pdf" in n],
                gains=[n["gain"] for n in nodes if "gain" in n],
                iterations=[{k: r[k] for k in ("stage", "iteration", "mixtures", "seconds",
                            "score_per_frame", "failed", "peak_parent_bytes")} for r in records[1:]])


def evaluate(cfg, out, root, jobs):
    from ruasr.cli.main import main as cli
    cli(["evaluate", "--model", str(out), "--data", cfg["dev"],
         "--metrics", str(root / "evaluation.json"), "--out", str(root / "hypotheses.tsv"),
         "--jobs", str(jobs), "--show", "1"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("--trust-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--start", choices=STAGES, default="check",
                        help="require cached outputs of earlier stages, always verify source files")
    parser.add_argument("--end", choices=STAGES,
                        help="run through this stage, reusing verified inputs")
    parser.add_argument("--check-parity", action="store_true")
    args = parser.parse_args()
    recipe_cfg = recipe(args.experiment, tri=True)
    tri = recipe_cfg["tri"]
    if args.jobs is None:
        args.jobs = recipe_cfg["jobs"]
    if args.end is None:
        args.end = "save" if args.experiment in ("smoke", "E02") else "evaluate"
    first = STAGES.index(args.start)
    if first > STAGES.index(args.end):
        parser.error("--start follows --end")
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if first >= STAGES.index("pack"):
        from ruasr.cli.main import main as cli
        out = Path(tri["model"])
        root = Path(tri["experiment"])
        load_tied(out)
        if args.start == "pack":
            cli(["pack", "--model", str(out), "--lm", recipe_cfg["lm"],
                 "--lexicon", recipe_cfg["decoding_lexicon"]])
        if args.end == "evaluate":
            evaluate(recipe_cfg, out, root, args.jobs)
        return
    if args.experiment == "E02":
        gate = Path("experiments/E02_smoke/metrics.json")
        if not gate.exists() or load_json(gate)["dev"]["failed"]:
            parser.error("finish the triphone smoke experiment first")
    source = Path(recipe_cfg["source_mono"])
    root, out = Path(tri["experiment"]), Path(tri["model"])
    prep = root / "preparation"
    if (root / "config.json").exists() and not args.resume and STAGES.index(args.end) >= 4:
        parser.error("use --resume for an existing experiment")
    prerequisites = {"tree": prep / "stats.npz", "init": prep / "tree.json",
                     "em": root / "checkpoints/00000/state.json",
                     "align": root / "checkpoints" / f"{sum(tri['iterations']):05d}" / "state.json",
                     "save": root / "alignments/index.tsv"}
    for stage, required in prerequisites.items():
        if first >= STAGES.index(stage) and not required.is_file():
            parser.error(f"missing prerequisite {required}")
    timers = {}
    start = time.monotonic()

    def done(stage):
        nonlocal start
        timers[stage] = time.monotonic() - start
        print(f"{stage}: {timers[stage]:.2f}s", flush=True)
        start = time.monotonic()
        return stage == args.end

    rows, store, paths, mono, lex, ident, pause = inputs(
        source, Path(recipe_cfg["mono"]["model"]), Path(recipe_cfg["data"]),
        Path(recipe_cfg["feature_store"]), Path(recipe_cfg["training_lexicon"]), args.trust_cache)
    if done("check"):
        return
    contexts, records, sil = expand(rows, store, paths, mono, lex)
    del paths, lex
    prep.mkdir(exist_ok=True, parents=True)
    print(f"{len(rows)} utterances, {len(contexts)} HMMs", flush=True)
    if done("expand"):
        return
    stat_file = prep / "stats.npz"
    params = (records, contexts[:, 1], mono.bank.pdf_ids, sil, mono.dim)
    reused = stat_file.exists()
    if not reused:
        save_moments(stat_file, accumulate(*params, args.jobs), contexts, ident)
    stats = load_moments(stat_file, contexts, ident, mono.dim)
    if args.check_parity:
        if args.jobs == 1:
            parser.error("--check-parity requires --jobs > 1")
        ref = accumulate(*params, 1)
        parallel = accumulate(*params, args.jobs) if reused else stats
        for key in ("occ", "sums", "sumsq"):
            for data in (stats, parallel):
                np.testing.assert_allclose(getattr(ref, key), getattr(data, key), rtol=1e-10, atol=1e-8)
        print("Serial/parallel statistics match", flush=True)
    if done("stats"):
        return
    qs = questions(mono.phones)
    max_leaves, min_child = tri["max_leaves"], tri["min_child"]
    stats_hash = checksum(stat_file)
    tree_path = prep / "tree.json"
    if not tree_path.exists():
        obj = build_tree(contexts, stats, qs, max_leaves, min_child)
        obj["statistics_sha256"] = stats_hash
        atomic_json(prep / "questions.json", qs)
        atomic_json(tree_path, obj)
    obj = load_json(tree_path)
    if (obj["statistics_sha256"] != stats_hash or load_json(prep / "questions.json") != qs
            or obj["limits"]["max_leaves"] != max_leaves
            or obj["limits"]["min_child_occupancy"] != min_child):
        raise ValueError("incompatible cached tree")
    tree = ContextTree(obj, qs)
    print(f"{tree.n_pdf} leaves", flush=True)
    if done("tree"):
        return
    cfg, prior = store.cfg, store.prior
    train_cfg = TrainConfig(algorithm=recipe_cfg["algorithm"], seed=recipe_cfg["seed"], n_jobs=args.jobs, sil_prob=pause,
                            mixtures=tri["mixtures"], iters=tri["iterations"])
    ident.update(tree=digest(obj), statistics=stats_hash)
    run = Experiment(root, train_cfg, cfg, prior, ident, resume=(root / "config.json").exists())
    if run.step < 0:
        model, fallback = initialize(mono, contexts, stats, tree, np.array(obj["variance_floor"]))
        atomic_json(prep / "fallback.json", fallback)
        run.initialize_tied(model)
    fallback = load_json(prep / "fallback.json")
    model, step = run.restore()
    if (model.sil_hmm_id != sil or not np.array_equal(model.contexts, contexts)
            or not np.array_equal(model.bank.pdf_ids, tree.mapping(contexts))
            or not np.array_equal(model.bank.transition_ids, contexts[:, 1])):
        raise ValueError("checkpoint mappings disagree with tree")
    if done("init"):
        return
    items = [(ref, words) for _, ref, _, words in records]
    if step < sum(train_cfg.iters):
        model = train_acoustic(items, mono.phones, mono.dim, train_cfg, cfg.frame_shift_ms / 1000,
                               on_iteration=run.checkpoint, restored=(model, step))
    if done("em"):
        return
    run.alignments(frame_alignments(model, zip((u.id for u in rows), items), pause))
    files, final_hash = alignment_index(root / "alignments", rows, store.refs)
    same = np.arange(len(contexts))
    frames = 0
    for uid, ref, _, words in records:
        a = read_alignment(files[uid])
        if len(a) != ref.frames:
            raise ValueError(uid)
        state_runs(a, words, same, model.bank.pdf_ids, sil)
        frames += len(a)
    if done("align"):
        return
    save_tied(out, model, cfg, prior, obj, qs)
    loaded, lookup, feat_cfg, cmn = load_tied(out)
    x = records[0][1].read()[:64]
    np.testing.assert_allclose(model.scorer().log_likelihoods(x), loaded.scorer().log_likelihoods(x),
                               rtol=1e-5, atol=1e-3)
    if feat_cfg != cfg or not np.array_equal(cmn, prior):
        raise ValueError("frontend mismatch")
    report = diagnostics(model, obj, stats, fallback, run.records)
    report.update(frames=frames, aligned=len(rows), alignment_sha256=final_hash,
                  dev=compare(load_data_dir(recipe_cfg["dev"], need_text=True),
                              mono, loaded, lookup, cfg, prior, pause, args.jobs,
                              lexicon=Lexicon.load(recipe_cfg["training_lexicon"]),
                              contextual=recipe_cfg.get("contextual_reference",False)))
    if report["dev"]["failed"] or any(r["failed"] for r in run.records[1:]):
        raise ValueError("unreachable training or development paths")
    done("save")
    report.update(seconds=timers, peak_parent_bytes=peak_rss())
    if (root / "metrics.json").is_file():
        previous = load_json(root / "metrics.json")
        report["last_run_seconds"] = timers
        report["seconds"] = previous["seconds"]
    atomic_json(root / "metrics.json", report)
    print(report["dev"])
    if args.end == "save":
        return
    from ruasr.cli.main import main as cli
    cli(["pack", "--model", str(out), "--lm", recipe_cfg["lm"],
         "--lexicon", recipe_cfg["decoding_lexicon"]])
    if done("pack"):
        return
    evaluate(recipe_cfg, out, root, args.jobs)
    done("evaluate")
    atomic_json(root / "timings.json", dict(seconds=timers, peak_parent_bytes=peak_rss()))


if __name__ == "__main__":
    main()
