from dataclasses import dataclass


@dataclass(frozen=True)
class Merchant:
    id: str
    name: str
    country: str
    volume_score: float  # higher = more transaction volume
