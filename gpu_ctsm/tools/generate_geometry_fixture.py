"""Compile forward crown, LAI/SAI, crown depth and vegetation-layer source routines."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
from generate_vegetation_fixture import ROOT,FILES
from generate_woody_fixture import make_woody_program,routine


def function(source,name):
    lines=source.splitlines();a=next(i for i,s in enumerate(lines) if 'function '+name+'(' in s)
    b=next(i for i in range(a,len(lines)) if 'end function '+name in lines[i])
    return '\n'.join(lines[a:b+1])


def main():
    src={k:p.read_text() for k,p in FILES.items()}
    extra_files=dict(leaf=ROOT/'src/fates/biogeophys/LeafBiophysicsMod.F90',params=ROOT/'src/fates/main/EDParamsMod.F90')
    src.update({k:p.read_text() for k,p in extra_files.items()})
    code=make_woody_program(src).replace('program fixture\n\nimplicit none',
        'program fixture\nuse FatesConstantsMod,only:calloc_abs_error\nuse DamageMainMod,only:GetCrownReduction\nimplicit none')
    code=code.replace('type params_type\n','''type params_type
integer::allom_dmode(1)
real(r8)::allom_blca_expnt_diff(1),allom_d2ca_coefficient_min(1),allom_d2ca_coefficient_max(1)
real(r8)::slamax(1),leafn_vert_scaler_coeff1(1),leafn_vert_scaler_coeff2(1),allom_sai_scaler(1)
real(r8)::allom_h2cd1(1),allom_h2cd2(1)
''',1)
    declarations='''real(r8),parameter::dinc_vai(3)=[.5_r8,1._r8,2._r8],dlower_vai(3)=[0._r8,.5_r8,1.5_r8]
real(r8),parameter::fates_unset_r8=-999._r8
real(r8)::ca,cd,tl,ts,raw_l,raw_s,lc,above(2),snow,top,bot,el(3),es(3),totl(3),tots(3)
integer::nv,cl,iv'''
    code=code.replace('prt_params%allom_dbh_maxheight=30._r8\n',declarations+'\nprt_params%allom_dbh_maxheight=30._r8\n',1)
    body='''
prt_params%allom_dmode=1;prt_params%allom_h2cd1=.5_r8;prt_params%allom_h2cd2=1.2_r8
prt_params%allom_blca_expnt_diff=.1_r8;prt_params%allom_d2ca_coefficient_min=.5_r8;prt_params%allom_d2ca_coefficient_max=1._r8
prt_params%slamax=.04_r8;prt_params%leafn_vert_scaler_coeff1=.00963_r8;prt_params%leafn_vert_scaler_coeff2=2.43_r8
prt_params%allom_sai_scaler=.1_r8
prt_params%allom_hmode=3;prt_params%allom_d2h1=1.1_r8;prt_params%allom_d2h2=.6_r8;prt_params%allom_d2h3=0._r8
do k=1,22
 i=(k-1)/4+1;j=mod(k-1,4)
 if(k>20)then
 i=2;j=0
 endif
 prt_params%allom_lmode=i;d=10._r8;damage=1;lc=.12_r8;elong=1._r8;cl=1;above=0._r8;snow=0._r8
 prt_params%allom_dmode=1;prt_params%allom_h2cd1=.5_r8
 if(j==1)then
 d=40._r8;damage=2;cl=2;above(1)=2._r8
 endif
 if(j==2)lc=20._r8
 if(j==3)then
 lc=0._r8;elong=.5_r8;snow=4._r8
 endif
 if(k==21)then
 prt_params%allom_dmode=2;prt_params%allom_h2cd1=.2_r8
 endif
 if(k==22)then
 prt_params%allom_dmode=2;prt_params%allom_h2cd1=2._r8
 endif
 call h_allom(d,ipft,h)
 call carea_allom(d,1._r8,.5_r8,ipft,damage,ca)
 call CrownDepth(h,ipft,cd)
 call tree_lai_sai(lc,ipft,ca,1._r8,cl,above,50._r8,d,damage,canopy_trim,elong,4,tl,ts)
 nv=GetNVegLayers(tl+ts);el=0._r8;es=0._r8;totl=0._r8;tots=0._r8
 do iv=1,nv
 call VegAreaLayer(tl,ts,h,iv,nv,ipft,snow,top,bot,el(iv),es(iv),totl(iv),tots(iv))
 enddo
 write(*,'(18(ES26.17E3,1X))')h,ca,cd,tl,ts,real(nv,r8),totl,tots,el,es
enddo
'''
    body+='''
prt_params%allom_lmode=2;prt_params%allom_dmode=1;prt_params%allom_h2cd1=.5_r8
damage=1;elong=1._r8;snow=0._r8;canopy_trim=.6_r8
do k=1,2
 above=0._r8
 do cl=1,2
 if(cl==1)then
 d=15._r8;lc=.12_r8*real(k,r8)
 else
 d=10._r8;lc=.08_r8
 endif
 call h_allom(d,ipft,h)
 call carea_allom(d,1._r8,.5_r8,ipft,damage,ca)
 call CrownDepth(h,ipft,cd)
 call tree_lai_sai(lc,ipft,ca,1._r8,cl,above,50._r8,d,damage,canopy_trim,elong,4,tl,ts)
 nv=GetNVegLayers(tl+ts);el=0._r8;es=0._r8;totl=0._r8;tots=0._r8
 do iv=1,nv
 call VegAreaLayer(tl,ts,h,iv,nv,ipft,snow,top,bot,el(iv),es(iv),totl(iv),tots(iv))
 enddo
 write(*,'(19(ES26.17E3,1X))') h,ca,cd,tl,ts,real(nv,r8),totl,tots,el,es,sum(above(1:cl-1))
 if(cl==1)above(1)=tl
 enddo
enddo
'''
    code=code.replace('contains\ninteger function fates_log()',body+'\ncontains\ninteger function fates_log()',1)
    routines='\n'.join(routine(src['allometry'],n) for n in ['carea_allom','carea_2pwr','carea_3pwr','tree_lai_sai','CrownDepth','VegAreaLayer'])
    routines+='\n'+'\n'.join([function(src['allometry'],'tree_lai'),function(src['allometry'],'tree_sai'),
        function(src['leaf'],'DecayCoeffVcmax'),function(src['params'],'GetNVegLayers')])
    routines+='''
subroutine size2dbh(size,pft,d,cap)
real(r8)::size,d,cap
integer::pft
error stop 'inverse crown allometry is outside fixture scope'
end subroutine
'''
    code=code.replace('\nend program\n','\n'+routines+'\nend program\n')
    with tempfile.TemporaryDirectory(prefix='ctsm-geometry-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[]
        result=subprocess.run([str(build/'fixture')],capture_output=True,text=True)
        if result.returncode:print(result.stdout[-3000:]);print(result.stderr);result.check_returncode()
        for line in result.stdout.splitlines():
            if line.strip() and 'dbh counter:' not in line:rows.append([float(v) for v in line.split()])
    assert len(rows)==98
    files=dict(FILES,**extra_files)
    metadata=dict(source_sha256={str(files[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary_assumptions=dict(crown_reduction_for_class_2=.25,vai_widths=[.5,1.,2.],inverse_crown='unselected hard-failing stub',
            strata_geometry=dict(row_order='upper then lower, repeated for each upper carbon value',
                upper_leaf_carbon=[.12,.24],lower_leaf_carbon=.08,upper_diameter=15.,lower_diameter=10.,
                canopy_trim=.6,leaf_mode=2,height_mode=3,depth_mode=1,
                lower_lai_above='computed upper tree LAI; upper stratum crown fraction within vegetated area is one',
                final_column='cumulative total LAI supplied above this cohort')))
    path=ROOT/'gpu_ctsm/fixtures/geometry_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,geometry=rows[72:94],strata_geometry=rows[94:]),indent=2)+'\n');print(path)
if __name__=='__main__':main()
