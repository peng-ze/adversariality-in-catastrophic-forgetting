from core.model.backbone import *
from core.model.buffer import *

from .finetune import Finetune
from .icarl import ICarl
from .lucir import LUCIR
from .lwf import LWF
from .wa import WA
from .bic import bic
from .ewc import EWC
from .ocm import OCM
from .eraml import ERAML
from .erace import ERACE
from .der import DER
from .dualprompt import DualPrompt
from .l2p import L2P
from .codaprompt import CodaPrompt
# from .InfLoRA import InfLoRA
from .praka import PRAKA
from .speed_control import SpeedControl
from .spectral_freezing import SpectralFreezing
from .dual_linear import SelfAwareLinears 

from .alignment_change import DLNFinetune, PrincipalSpaceOnly, SecondOrderApproximatedLossLandscape
from .higher_orders import HigherOrderAlignmentRecordedFinetune, HigherOrders
