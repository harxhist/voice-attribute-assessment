"""The /analyze response contract.

Public Pydantic models for the API contract (docs/LLD.md §4).
The authoritative contract is docs/contract/openapi.yaml.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

GenderLabel = Literal["male", "female", "unknown"]
AgeBracketLabel = Literal["18-30", "31-45", "46-60", "60+", "unknown"]
AudioQuality = Literal["good", "degraded", "insufficient"]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class _Attr(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confidence: Confidence = 0.0

    @model_validator(mode="after")
    def _unknown_has_zero_confidence(self):
        if self.prediction == "unknown" and self.confidence != 0.0:
            raise ValueError("unknown must carry confidence 0.0")
        return self


class GenderAttribute(_Attr):
    prediction: GenderLabel = "unknown"


class AgeBracketAttribute(_Attr):
    prediction: AgeBracketLabel = "unknown"


class LanguageAttribute(_Attr):
    prediction: Annotated[str, Field(pattern=r"^(unknown|[a-z]{2,3})$")] = "unknown"


# Backward-compatible generic alias so existing code (`from app.models import Attribute`)
# continues to import. New code should use the typed attribute classes.
class Attribute(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction: str = "unknown"
    confidence: Confidence = 0.0

    @model_validator(mode="after")
    def _unknown_has_zero_confidence(self):
        if self.prediction == "unknown" and self.confidence != 0.0:
            raise ValueError("unknown must carry confidence 0.0")
        return self


class AnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contact_id: str  # UUID string; echoed from request or generated
    gender: GenderAttribute = Field(default_factory=GenderAttribute)
    age_bracket: AgeBracketAttribute = Field(default_factory=AgeBracketAttribute)
    language: LanguageAttribute = Field(default_factory=LanguageAttribute)
    processing_ms: Annotated[int, Field(ge=0)] = 0
    audio_quality: AudioQuality = "insufficient"
