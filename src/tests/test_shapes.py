import torch
from pct.engine.registry import MODEL_REG, RENDER_REG, ATTR_REG, AVAIL_REG, TASK_REG

def test_forward_shapes():
    B,T,m,k,d = 4, 16, 8, 32, 64
    y = torch.randn(B,T,m)
    model = MODEL_REG['ssm'](m=m,k=k)
    renderer = RENDER_REG['linear'](k=k,d=d)
    attrib = ATTR_REG['gate'](alpha=1.0)
    avail = AVAIL_REG['ms_complexity']()
    task = TASK_REG['T1'](k=k,d=d)
    I = torch.rand(B,T,1)
    z = model.infer(y, precision_self=None)
    C = renderer(z)
    C_tilde = attrib.gate(C, I)
    A = avail.proxy(y); P_hat = avail.estimate(A)
    task_loss, metrics = task.loss(z, C_tilde, {"self_label": (torch.rand(B,T,1)>0.5).float()})
    assert z.shape == (B,T,k)
    assert C.shape == (B,T,d)
    assert C_tilde.shape == (B,T,d)
    assert P_hat.shape == (B,T,1)
