"""ldalab: Latent Dirichlet Allocation from first principles in NumPy."""

from .corpus import Corpus, Vocabulary, tokenize
from .evaluate import (
    document_completion_perplexity,
    npmi_coherence,
    topic_diversity,
    topic_recovery,
    umass_coherence,
)
from .gibbs import CollapsedGibbsLDA, fold_in, minka_alpha_update
from .synthetic import block_topics, random_topics, sample_corpus
from .variational import VariationalLDA

__all__ = [
    "Corpus",
    "Vocabulary",
    "tokenize",
    "CollapsedGibbsLDA",
    "VariationalLDA",
    "fold_in",
    "minka_alpha_update",
    "block_topics",
    "random_topics",
    "sample_corpus",
    "document_completion_perplexity",
    "npmi_coherence",
    "umass_coherence",
    "topic_diversity",
    "topic_recovery",
]

__version__ = "0.1.0"
