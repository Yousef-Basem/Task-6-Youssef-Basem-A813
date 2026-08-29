from typing import Dict, List, Tuple
import nltk
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer


class CaptionEvaluator:
    """
    Evaluator for Image Captioning models using BLEU-1..4, ROUGE-L, and METEOR.
    """

    def __init__(self):
        # Ensure NLTK wordnet & omw are available for METEOR
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)

        self.smoothing = SmoothingFunction().method1
        self.rouge_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def evaluate_corpus(
        self,
        references_list: List[List[str]],
        hypotheses: List[str],
    ) -> Dict[str, float]:
        """
        Evaluate full corpus of predictions against references.
        Args:
            references_list: List of reference caption lists for each image [[ref1, ref2, ...], ...]
            hypotheses: List of predicted captions [hyp1, hyp2, ...]
        Returns:
            Dictionary with BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE-L, and METEOR scores.
        """
        # Tokenize for BLEU: list of list of tokenized refs, and list of tokenized hyp
        tokenized_refs: List[List[List[str]]] = []
        tokenized_hyps: List[List[str]] = []

        for refs, hyp in zip(references_list, hypotheses):
            tok_refs = [r.strip().split() for r in refs if r.strip()]
            tok_hyp = hyp.strip().split()
            tokenized_refs.append(tok_refs)
            tokenized_hyps.append(tok_hyp)

        # Corpus BLEU scores
        bleu1 = corpus_bleu(
            tokenized_refs,
            tokenized_hyps,
            weights=(1.0, 0, 0, 0),
            smoothing_function=self.smoothing,
        )
        bleu2 = corpus_bleu(
            tokenized_refs,
            tokenized_hyps,
            weights=(0.5, 0.5, 0, 0),
            smoothing_function=self.smoothing,
        )
        bleu3 = corpus_bleu(
            tokenized_refs,
            tokenized_hyps,
            weights=(0.333, 0.333, 0.333, 0),
            smoothing_function=self.smoothing,
        )
        bleu4 = corpus_bleu(
            tokenized_refs,
            tokenized_hyps,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=self.smoothing,
        )

        # Average ROUGE-L and METEOR scores over dataset
        rouge_l_f1_list: List[float] = []
        meteor_list: List[float] = []

        for refs, hyp in zip(references_list, hypotheses):
            # Best ROUGE-L among reference captions
            best_rouge_l = 0.0
            for ref in refs:
                score = self.rouge_scorer.score(ref, hyp)["rougeL"].fmeasure
                if score > best_rouge_l:
                    best_rouge_l = score
            rouge_l_f1_list.append(best_rouge_l)

            # METEOR score (tokenized lists)
            tok_refs = [r.strip().split() for r in refs if r.strip()]
            tok_hyp = hyp.strip().split()
            try:
                m_score = meteor_score(tok_refs, tok_hyp)
            except Exception:
                m_score = 0.0
            meteor_list.append(m_score)

        avg_rouge_l = sum(rouge_l_f1_list) / max(len(rouge_l_f1_list), 1)
        avg_meteor = sum(meteor_list) / max(len(meteor_list), 1)

        return {
            "BLEU-1": float(bleu1 * 100),
            "BLEU-2": float(bleu2 * 100),
            "BLEU-3": float(bleu3 * 100),
            "BLEU-4": float(bleu4 * 100),
            "ROUGE-L": float(avg_rouge_l * 100),
            "METEOR": float(avg_meteor * 100),
        }


def compute_all_metrics(
    references_list: List[List[str]],
    hypotheses: List[str],
) -> Dict[str, float]:
    """Helper function to compute all metrics."""
    evaluator = CaptionEvaluator()
    return evaluator.evaluate_corpus(references_list, hypotheses)
