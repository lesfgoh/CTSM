"""Compile source soil-color, snow blending, transmitted-light and scheduler laws."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
FILES={k:ROOT/p for k,p in dict(albedo='src/biogeophys/SurfaceAlbedoMod.F90',
    radiation='src/biogeophys/SurfaceRadiationMod.F90',schedule='src/cpl/nuopc/lnd_comp_nuopc.F90').items()}


def main():
    src={k:p.read_text() for k,p in FILES.items()}
    tables={n:'\n'.join(re.findall(r'       (?:albsat|albdry)\(1:'+str(n)+r',\d\) = \(/.*?/\)',src['albedo'],re.S)) for n in (8,20)}
    a=src['albedo'].index('                inc    = max(0.11_r8-0.40_r8*h2osoi_vol')
    soil=src['albedo'][a:src['albedo'].index('             else if',a)]
    blend='\n'.join(line for line in src['albedo'].splitlines() if
        line.strip().startswith(('albgrd(c,ib) = albsod(c,ib)*','albgri(c,ib) = albsoi(c,ib)*')))
    a=src['radiation'].index('             trd(p,ib) = forc_solad_col')
    radiation=src['radiation'][a:src['radiation'].index('             fsa(p)  = fsa(p)  + absrad',a)]
    a=src['radiation'].index('             if (snl(c) == 0) then',a)
    fallback=src['radiation'][a:src['radiation'].index('             if (use_snicar_frc)',a)]
    a=src['schedule'].index('    if (nstep == 1) then',src['schedule'].index('Determine doalb based on nextsw_cday'))
    schedule=src['schedule'][a:src['schedule'].index('    end if',a)+len('    end if')]
    cases=[dict(classes=n,color=c,water=w,snow_fraction=f,resolved=r,subgrid=s) for n,c,w,f,r,s in
        [(8,1,0.,0.,False,True),(8,8,.1,.4,True,True),(20,1,.3,1.,True,True),
         (20,20,0.,.25,True,True),(20,12,.2,.6,False,True),(20,5,.05,.3,True,False)]]
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),p=1,c=1,l=1,istdlak=99
type land_type
integer::itype(1)=0
end type
type(land_type)::lun
integer::ib,soilcol,snl(1),nstep,isoicol(1)
logical::use_subgrid_fluxes,doalb
real(r8)::albsat(20,2),albdry(20,2),h2osoi_vol(1,1),inc
real(r8)::albsod(1,2),albsoi(1,2),albsnd(1,2),albsni(1,2),albgrd(1,2),albgri(1,2),frac_sno_albedo(1)
real(r8)::forc_solad_col(1,2),forc_solai(1,2),ftdd(1,2),ftid(1,2),ftii(1,2),trd(1,2),tri(1,2)
real(r8)::albsnd_hst(1,2),albsni_hst(1,2),sabg_soil(1),sabg_snow(1),sabg(1),absrad
integer,parameter::g=1
real(r8)::nextsw_cday,caldayp1
forc_solad_col(1,:)=[200._r8,150._r8];forc_solai(1,:)=[60._r8,80._r8]
ftdd=.6_r8;ftid=.1_r8;ftii=.7_r8
albsnd(1,:)=[.8_r8,.5_r8];albsni(1,:)=[.75_r8,.45_r8]
albsnd_hst=albsnd;albsni_hst=albsni
'''
    for case in cases:
        program+=tables[case['classes']]+'\n'
        program+=f"isoicol={case['color']}\nh2osoi_vol={case['water']:.17e}_r8\nfrac_sno_albedo={case['snow_fraction']:.17e}_r8\n"
        program+=f"snl={-1 if case['resolved'] else 0}\nuse_subgrid_fluxes={'.true.' if case['subgrid'] else '.false.'}\n"
        program+='sabg_soil=0._r8;sabg_snow=0._r8;sabg=0._r8\ndo ib=1,2\n'+soil+'\n'+blend+'\n'+radiation+'\n'+fallback+'\nenddo\n'
        program+="write(*,'(9(ES26.17E3,1X))') albsod,albgrd,albgri,sabg_soil,sabg_snow,sabg\n"
    schedules=[(1,.5,.5),(1,.5000000002,.5),(2,-.5,.5),(2,-.50001,.5),(8,10.,10.)]
    for n,nextday,day in schedules:
        program+=f'nstep={n}\nnextsw_cday={nextday:.17e}_r8\ncaldayp1={day:.17e}_r8\n'+schedule+"\nwrite(*,'(I1)') merge(1,0,doalb)\n"
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-ground-optics-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],text=True).splitlines()
    assert len(rows)==len(cases)+len(schedules)
    for case,row in zip(cases,rows):case['expected']=[float(x) for x in row.split()]
    payload=dict(metadata=dict(source_sha256={str(FILES[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Ordinary soil/crop; prescribed spectral snow albedos and normalized transmission; not SNICAR RT.'),
        cases=cases,schedules=[dict(nstep=n,nextsw_cday=t,caldayp1=d,doalb=bool(int(row))) for (n,t,d),row in zip(schedules,rows[len(cases):])])
    path=ROOT/'gpu_ctsm/fixtures/ground_optics_reference.json'
    path.write_text(json.dumps(payload,indent=2)+'\n');print(path)


if __name__=='__main__':main()
