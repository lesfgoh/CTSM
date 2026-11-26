"""Synthetic canopy energy with Monin–Obukhov feedback (prescribed soil).

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/surface_canopy.py
"""
import jax
from canopy_energy import evaluate

if __name__=='__main__':
    for night in (False,True):
        output=jax.jit(lambda:evaluate(surface_layer=True,night=night))()
        print('night' if night else 'day','valid=',bool(output.valid),
              'Tveg=',float(output.energy.temperature),'zeta=',float(output.zeta),
              'wind=',float(output.effective_wind),'residual=',output.stability_residual)
        if not bool(output.valid):
            raise RuntimeError('Surface/energy/physiology root failed')
    gradient=jax.jit(jax.grad(lambda vc:evaluate(vcmax25top=vc,surface_layer=True).canopy.patch.leaf_gpp))(50.)
    print('d(GPP)/d(vcmax25top)=',float(gradient))
