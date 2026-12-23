from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union


@dataclass
class ProbabilityQuestion:
    instructions: str


@dataclass
class ScoreQuestion:
    instructions: str
    criteria: List[str] = field(default_factory=list)


@dataclass
class ChoiceQuestion:
    instructions: str
    criteria: Dict[str, str] = field(default_factory=dict)


DecisionQuestion = Union[ProbabilityQuestion, ScoreQuestion, ChoiceQuestion]


@dataclass
class ProbabilityResult:
    probability: float


@dataclass
class ScoreResult:
    score: float
    confidence: float = 0.91


@dataclass
class ChoiceResult:
    choice: str
    probabilities: Dict[str, float]
    confidence: float = 0.92


@dataclass
class GeminiDecisionResponse:
    probabilities: Dict[str, ProbabilityResult]
    scores: Dict[str, ScoreResult]
    choices: Dict[str, ChoiceResult]
    engine: str = "gemini_decision"
    model: Optional[str] = None
    fallback_used: bool = False
