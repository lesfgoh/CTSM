"""Snapshot pinned Fortran optical parameter arrays as Python tuples."""
import hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NAMES=('g_wvl','g_b0','g_b1','g_b2','g_F07_c0','g_F07_c1','g_F07_c2',
       'g_F07_p0','g_F07_p1','g_F07_p2','bcint_wvl','bcint_d0','bcint_d1',
       'bcint_d2','bcint_m','bcint_n','dstint_wvl','dstint_a1','dstint_a2','dstint_a3')


def main():
    source=(ROOT/'src/biogeophys/SnowSnicarMod.F90').read_text()
    clean=re.sub(r'!.*','',source)
    out='"""Generated optical constants from pinned SnowSnicarMod.F90; do not edit."""\n'
    out+=f'SOURCE_SHA256 = {hashlib.sha256(source.encode()).hexdigest()!r}\n'
    for name in NAMES:
        match=re.search(r'::\s*'+name+r'\([^\n]*?\)\s*=\s*&?\s*\(/(.*?)/\)',clean,re.S|re.I)
        if match is None:raise ValueError(name)
        values=tuple(float(v.replace('_r8','')) for v in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?_r8',match[1]))
        out+=f'{name.upper()} = {values!r}\n'
    path=ROOT/'gpu_ctsm/src/gpu_ctsm/radiation/_snicar_constants.py'
    path.write_text(out);print(path)


if __name__=='__main__':main()
