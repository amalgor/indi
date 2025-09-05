from ..core.generative import StateSpaceModel
from ..core.renderer import LinearRho
from ..core.attribution import SelfGate
from ..core.availability import MultiScaleComplexity
from ..benches.tasks.precision_conflict import Task

MODEL_REG = {"ssm": StateSpaceModel}
RENDER_REG = {"linear": LinearRho}
ATTR_REG   = {"gate": SelfGate}
AVAIL_REG  = {"ms_complexity": MultiScaleComplexity}
TASK_REG   = {"T1": Task}
