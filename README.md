# lda_topic_lab

Latent Dirichlet Allocation built from first principles in NumPy: a collapsed Gibbs sampler with Minka hyperparameter learning, batch and online (stochastic) variational Bayes, and the evaluation tools you actually need to tell a good topic model from a bad one. No scikit learn, no gensim, no SciPy. Even `digamma` and the Hungarian assignment used for scoring are implemented here.

```
$ python -m ldalab demo
synthetic corpus: 200 docs, 12169 tokens, V=60, K=5

 gibbs: mean JS to truth 0.0219  worst 0.0258  NPMI +0.498  (6.0s)
    vb: mean JS to truth 0.0252  worst 0.0297  NPMI +0.498  (6.2s)
online: mean JS to truth 0.0220  worst 0.0448  NPMI +0.499  (9.2s)
```

## Why this exists

LDA is usually consumed as a black box: call `fit`, print top words, squint. That hides the interesting parts: two completely different inference algorithms that optimise different things, local optima that silently merge topics, and evaluation metrics that disagree with each other. This project makes all of that inspectable and, more importantly, *testable*. It generates corpora from the LDA generative story with known topics, so "did inference work?" becomes a number (Jensen Shannon divergence to the planted topics after optimal matching) instead of a vibe.

## What is in the box

| Module | What it does |
| --- | --- |
| `ldalab/gibbs.py` | Collapsed Gibbs sampler (Griffiths and Steyvers 2004) over word major count tables, log joint `log p(w, z)` trace, asymmetric alpha learned with Minka's fixed point iteration (Wallach, Mimno and McCallum 2009), and fold in inference for unseen documents |
| `ldalab/variational.py` | Mean field VB with the per document E step from Hoffman, Blei and Bach (2010); batch mode with warm started gammas, online mode with Robbins Monro step sizes `rho_t = (tau0 + t)^(-kappa)`, exact ELBO, perplexity bound, k means++ style seeding and best of N restarts |
| `ldalab/evaluate.py` | Document completion perplexity, UMass and NPMI coherence, topic diversity, recovery against ground truth |
| `ldalab/synthetic.py` | Samplers for the LDA generative process (block structured or Dirichlet random topics) that also return the true theta and z |
| `ldalab/corpus.py` | Tokeniser with a built in stop list, vocabulary pruning by document frequency, bag of words views, train/test splits |
| `ldalab/mathutil.py` | `digamma`, `gammaln`, Dirichlet expectations, JS divergence, O(n^3) Kuhn Munkres assignment |
| `ldalab/cli.py` | `demo` and `fit` commands |

## Running it

Requires Python 3.10+ and NumPy.

```bash
git clone https://github.com/MohammadHossinzehi/lda_topic_lab
cd lda_topic_lab
pip install -e ".[test]"        # or just: pip install numpy pytest

python -m ldalab demo           # planted topic recovery, all three algorithms
python -m pytest                # 56 tests, about 20 seconds
```

Fit your own text. A file is read as one document per line; a folder is read as one document per `.txt` file.

```bash
python -m ldalab fit notes.txt -k 8
python -m ldalab fit corpus_dir/ -k 20 --method online --batch-size 64 --iters 50
python -m ldalab fit notes.txt -k 8 --optimize-alpha 10 --json > topics.json
```

Sample output on a small three theme corpus:

```
150 docs  3000 tokens  V=24  method=gibbs

topic  0  npmi +0.349  umass   -22.49  | pasta garlic tomato flour basil simmer olive oven goalkeeper striker
topic  1  npmi +0.343  umass   -30.31  | scheduler kernel paging interrupt process syscall memory thread garlic pasta
topic  2  npmi +0.352  umass   -28.31  | goalkeeper striker stadium league penalty referee coach transfer scheduler kernel

topic diversity 0.333
held out document completion perplexity 12.6
```

As a library:

```python
from ldalab import Corpus, CollapsedGibbsLDA, VariationalLDA, npmi_coherence

corpus = Corpus.from_texts(texts, min_df=2, max_df_ratio=0.5)
gibbs = CollapsedGibbsLDA(10, alpha=0.1, beta=0.01, optimize_alpha_every=10).fit(corpus, sweeps=300)
vb = VariationalLDA(10).fit_online(corpus, batch_size=64, passes=5, restarts=3)
print(gibbs.top_words(corpus.vocab, 8))
print(npmi_coherence(vb.topic_word, corpus))
theta_new = gibbs.infer(new_doc_ids)
```

## Design notes

**Gibbs inner loop.** Every resample needs the column `n_kw` for one word across all topics. Storing the table as `nwk[V, K]` makes that row contiguous, and each token costs one vector expression plus a `cumsum`/`searchsorted` draw. Uniforms for a whole document are drawn up front. It is pure Python per token, so it is a teaching and research implementation rather than a replacement for a C sampler, but it handles tens of thousands of tokens in seconds.

**Online VB step sizes.** `kappa` must lie in (0.5, 1] so that the sum of rho diverges and the sum of rho squared converges; the constructor rejects anything else, and a test checks the logged step sizes against the closed form schedule.

**Local optima are real, and the code is honest about them.** The most interesting thing this project found is how differently the algorithms behave from a cold start. Across the demo and test corpora the Gibbs sampler recovered the planted topics from 10 of the 11 seeds I tried, while batch VB from Hoffman's near uniform initialisation landed in a "two topics merged into one" optimum most of the time (mean JS around 0.2 to 0.3 instead of 0.02). Starting from the true topics gave an ELBO thousands of nats higher, which proved it was a local optimum and not a bug. The fix has two parts:

* `init="seeded"` gives each topic the word counts of one document, chosen k means++ style by squared Hellinger distance, so topics start apart.
* `restarts=N` reruns from fresh seeds and keeps the run with the highest ELBO. Every run optimises the same objective, so picking by ELBO is legitimate and needs no ground truth.

The same reasoning applies to Gibbs: a test pins down a seed whose chain gets stuck and shows that its log joint sits hundreds of nats below a healthy chain, so "run a few chains and keep the best `log p(w, z)`" works on real data where there is nothing to compare against.

**Warm started gammas in batch mode.** Resetting every document's gamma each iteration (as online VB must) breaks the coordinate ascent argument. Batch mode carries gamma across iterations, which is why its ELBO can be asserted to be non decreasing.

**Evaluation that does not cheat.** Perplexity is computed by *document completion*: theta is inferred from a random half of each held out document and only the other half is scored. Scoring words that were also used to fit theta flatters every model.

## Testing

The suite leans on oracles rather than snapshot numbers:

* **Exact posterior check for Gibbs.** On a five token corpus every one of the 32 topic assignments is enumerated and `p(z | w)` computed by brute force. A 30k sweep chain must match it to within 0.03 total variation distance. This catches off by one count bugs that still produce plausible topics.
* **ELBO is a true lower bound.** For an eight token corpus the exact evidence `log p(w)` is a finite sum over 256 assignments using the collapsed formulas. The fitted ELBO must be below it and within 3 nats of it.
* **Batch VB ascent.** ELBO never decreases across 40 iterations.
* **Mass conservation.** VB sufficient statistics sum to the token count, and `gamma_d - alpha` sums to each document's length.
* **Minka updates.** Never lower `log p(z | alpha)` on random count tables, and recover a known asymmetric alpha from 3000 simulated documents.
* **Recovery.** Gibbs, batch VB and online VB each recover planted topics with mean JS below 0.06.
* **Numerics.** `digamma` against known constants, the recurrence and a numerical derivative of `lgamma`; Dirichlet expectations against Monte Carlo; Hungarian against brute force permutations on 20 random matrices.
* **Metrics.** UMass and NPMI against hand computed values on a toy corpus; document completion perplexity of the uniform model equals V exactly.
* **CLI.** End to end `demo` and `fit --json` runs on a generated three theme corpus.

## References

* Blei, Ng, Jordan. *Latent Dirichlet Allocation*. JMLR 2003.
* Griffiths, Steyvers. *Finding scientific topics*. PNAS 2004.
* Hoffman, Blei, Bach. *Online Learning for Latent Dirichlet Allocation*. NeurIPS 2010.
* Minka. *Estimating a Dirichlet distribution*. 2000.
* Wallach, Mimno, McCallum. *Rethinking LDA: Why Priors Matter*. NeurIPS 2009.
* Wallach, Murray, Salakhutdinov, Mimno. *Evaluation Methods for Topic Models*. ICML 2009.
* Mimno et al. *Optimizing Semantic Coherence in Topic Models*. EMNLP 2011.
* Röder, Both, Hinneburg. *Exploring the Space of Topic Coherence Measures*. WSDM 2015.

## License

MIT
