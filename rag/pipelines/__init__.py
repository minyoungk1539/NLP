"""파이프라인 등록부. 새 파이프라인은 여기에 한 줄 추가."""
from .base import Pipeline, Prediction, ask_once
from .llm_only import LLMOnly
from .rag_baseline import RAGBaseline
from .routed import RoutedRAG
from .mmlu_exp import EXPERIMENTS
from .ewha_prompt import EwhaPrompt
from .ewha_prompt_v2 import EwhaPromptV2
from .ewha_xref import EwhaXref
from .ewha_xref_v2 import EwhaXrefV2
from .gen_wiki_v2 import GenWikiV2
from .gen_hybrid_law import GenHybridLaw
from .gen_hybrid_law_force import GenHybridLawForce
from .gen_hybrid_cont import GenHybridCont
from .gen_hybrid_chain import GenHybridChain

PIPELINES: dict[str, type[Pipeline]] = {
    cls.name: cls
    for cls in (
        LLMOnly,
        RAGBaseline,
        RoutedRAG,
        *EXPERIMENTS,
        EwhaPrompt,
        EwhaPromptV2,
        EwhaXref,
        EwhaXrefV2,
        GenWikiV2,
        GenHybridLaw,
        GenHybridLawForce,
        GenHybridCont,
        GenHybridChain,
        # MyMethod,   ← 새 파이프라인 등록
    )
}

__all__ = ["PIPELINES", "Pipeline", "Prediction", "ask_once"]
