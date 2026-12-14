from ruasr.language.arpa import ArpaLM
from .run import ROOT


def language(golos, size, arm):
    general = ArpaLM.load(str(ROOT/f"{size}.arpa"))
    if arm == "text":
        return general
    from .mix import Mixture
    return Mixture(golos, general)
