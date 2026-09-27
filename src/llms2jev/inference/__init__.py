"""Inference customization facade exposes probe encoding and distribution policy.
Compilation plans and response projection remain internal collaborators behind the
application service.
"""

from .distribution import DistributionPolicy, RelativeSupport
from .encoding import ProbeEncoder, StructuredProbeEncoder
from .probes import CandidateProbe

__all__ = [
    "CandidateProbe", "DistributionPolicy", "ProbeEncoder", "RelativeSupport",
    "StructuredProbeEncoder",
]
