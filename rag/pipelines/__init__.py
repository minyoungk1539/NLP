"""파이프라인 등록부. 새 파이프라인은 여기에 한 줄 추가."""
from .base import Pipeline, Prediction, ask_once
from .llm_only import LLMOnly
from .improved import VARIANTS
from .rag_baseline import RAGBaseline
from .ys import YS_VARIANTS
from .ys_prec import PREC_VARIANTS 
from .ys_tb import TB_VARIANTS
from .ys_debate import DEBATE_VARIANTS

PIPELINES: dict[str, type[Pipeline]] = {
    cls.name: cls
    for cls in (
        LLMOnly,
        RAGBaseline,
        *YS_VARIANTS,  # 윤서 파이프라인 재현·개선 (rag/pipelines/ys.py)
        *PREC_VARIANTS,
        *TB_VARIANTS,
        *DEBATE_VARIANTS,
        *VARIANTS,     # 개선 실험 v1~v7 (rag/pipelines/improved.py)
        # MyMethod,   ← 새 파이프라인 등록
    )
}

__all__ = ["PIPELINES", "Pipeline", "Prediction", "ask_once"]
