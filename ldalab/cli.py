"""Command line front end.

    python -m ldalab demo                      # synthetic recovery, Gibbs vs VB
    python -m ldalab fit docs.txt -k 8         # one document per line
    python -m ldalab fit corpus_dir/ -k 8 --method online
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .corpus import Corpus
from .evaluate import document_completion_perplexity, npmi_coherence, topic_diversity, topic_recovery, umass_coherence
from .gibbs import CollapsedGibbsLDA, fold_in
from .synthetic import block_topics, sample_corpus
from .variational import VariationalLDA


def _read_texts(path: Path) -> list[str]:
    if path.is_dir():
        return [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(path.rglob("*.txt"))]
    return [line for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]


def _fit(method: str, corpus: Corpus, k: int, args) -> tuple[np.ndarray, object]:
    if method == "gibbs":
        model = CollapsedGibbsLDA(
            k, alpha=args.alpha, beta=args.beta, optimize_alpha_every=args.optimize_alpha, seed=args.seed
        ).fit(corpus, sweeps=args.iters, log_every=max(1, args.iters // 10))
        return model.topic_word, model
    model = VariationalLDA(k, alpha=args.alpha, eta=args.beta, seed=args.seed)
    if method == "vb":
        model.fit_batch(corpus, iterations=args.iters, restarts=args.restarts)
    else:
        model.fit_online(
            corpus, batch_size=args.batch_size, passes=max(1, args.iters // 10), restarts=args.restarts
        )
    return model.topic_word, model


def cmd_demo(args) -> int:
    k, wpt = args.topics, args.words_per_topic
    truth = block_topics(k, wpt, noise=0.05)
    data = sample_corpus(truth, num_docs=args.docs, doc_length=(40, 80), alpha=0.2, seed=args.seed)
    corpus = data.corpus
    print(f"synthetic corpus: {corpus.num_docs} docs, {corpus.num_tokens} tokens, V={corpus.vocab_size}, K={k}\n")
    for method in ("gibbs", "vb", "online"):
        t0 = time.perf_counter()
        phi, _ = _fit(method, corpus, k, args)
        rec = topic_recovery(truth, phi)
        print(
            f"{method:>6}: mean JS to truth {rec['mean_js']:.4f}  worst {rec['max_js']:.4f}  "
            f"NPMI {np.mean(npmi_coherence(phi, corpus)):+.3f}  ({time.perf_counter() - t0:.1f}s)"
        )
    return 0


def cmd_fit(args) -> int:
    texts = _read_texts(Path(args.path))
    corpus = Corpus.from_texts(texts, min_df=args.min_df, max_df_ratio=args.max_df, max_vocab=args.max_vocab)
    if corpus.num_docs < 2:
        print("need at least two non empty documents", file=sys.stderr)
        return 2
    train, test = corpus.split(args.test_fraction, seed=args.seed) if args.test_fraction > 0 else (corpus, None)
    phi, model = _fit(args.method, train, args.k, args)
    umass = umass_coherence(phi, train)
    npmi = npmi_coherence(phi, train)
    result = {
        "method": args.method,
        "docs": corpus.num_docs,
        "tokens": corpus.num_tokens,
        "vocab": corpus.vocab_size,
        "topics": [
            {"id": i, "top_words": [corpus.vocab[w] for w in np.argsort(-phi[i])[: args.top]], "umass": u, "npmi": n}
            for i, (u, n) in enumerate(zip(umass, npmi))
        ],
        "diversity": topic_diversity(phi, n=min(25, corpus.vocab_size)),
    }
    if test is not None and test.num_docs:
        alpha = model.alpha
        infer = lambda d: fold_in(phi, alpha, d, iterations=30, burn_in=10, seed=args.seed)  # noqa: E731
        result["heldout_perplexity"] = document_completion_perplexity(phi, infer, test, seed=args.seed)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"{result['docs']} docs  {result['tokens']} tokens  V={result['vocab']}  method={args.method}\n")
    for t in result["topics"]:
        print(f"topic {t['id']:>2}  npmi {t['npmi']:+.3f}  umass {t['umass']:8.2f}  | {' '.join(t['top_words'])}")
    print(f"\ntopic diversity {result['diversity']:.3f}")
    if "heldout_perplexity" in result:
        print(f"held out document completion perplexity {result['heldout_perplexity']:.1f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ldalab", description="Latent Dirichlet Allocation from first principles")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--method", choices=["gibbs", "vb", "online"], default="gibbs")
        sp.add_argument("--iters", type=int, default=200, help="Gibbs sweeps or VB iterations")
        sp.add_argument("--alpha", type=float, default=0.1)
        sp.add_argument("--beta", type=float, default=0.01)
        sp.add_argument("--optimize-alpha", type=int, default=0, help="Minka update every N sweeps (Gibbs)")
        sp.add_argument("--batch-size", type=int, default=32)
        sp.add_argument("--restarts", type=int, default=4, help="restarts for vb and online, best ELBO kept")
        sp.add_argument("--seed", type=int, default=0)

    d = sub.add_parser("demo", help="recover planted topics from a synthetic corpus")
    common(d)
    d.add_argument("--topics", type=int, default=5)
    d.add_argument("--words-per-topic", type=int, default=12)
    d.add_argument("--docs", type=int, default=200)
    d.set_defaults(func=cmd_demo, iters=100)

    f = sub.add_parser("fit", help="fit a model to a text file (one doc per line) or a folder of .txt files")
    common(f)
    f.add_argument("path")
    f.add_argument("-k", type=int, default=10)
    f.add_argument("--top", type=int, default=10)
    f.add_argument("--min-df", type=int, default=2)
    f.add_argument("--max-df", type=float, default=0.5)
    f.add_argument("--max-vocab", type=int, default=5000)
    f.add_argument("--test-fraction", type=float, default=0.1)
    f.add_argument("--json", action="store_true")
    f.set_defaults(func=cmd_fit)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
