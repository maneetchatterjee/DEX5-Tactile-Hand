"""Reject geometry and reconstruction sources from the public distribution."""
from pathlib import Path
import ast,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
blocked={'.sldprt','.sldasm','.step','.stp','.stl','.iges','.igs','.brep','.obj','.dae','.urdf','.mjcf','.xml','.3mf','.sat','.x_t','.x_b'}
private_names={'original_cad','CAD_BUILD_SOURCE','private_assets'}
allowed_archives={'robotics/results/ppo_tactile.zip','robotics/results/ppo_no_tactile.zip'}
checkpoint_entries={'data','pytorch_variables.pth','policy.pth','policy.optimizer.pth','_stable_baselines3_version','system_info.txt'}
count=0
for p in ROOT.rglob('*'):
    rel=p.relative_to(ROOT)
    if not p.is_file() or any(x in ['.git','.venv','__pycache__','downloads'] for x in rel.parts):continue
    count+=1
    assert not any(x in private_names for x in rel.parts),rel
    assert p.suffix.lower() not in blocked,rel
    assert not rel.as_posix().startswith(('robotics/assets/','robotics/cad/')),rel
    assert not any(n in p.name.lower() for n in ['design_parameters','parts_manifest','mesh_manifest','layout_final','_trace.json']),rel
    if p.suffix.lower()=='.py':ast.parse(p.read_text(encoding='utf8'))
    if p.suffix.lower()=='.zip':
        assert rel.as_posix() in allowed_archives,rel
        with zipfile.ZipFile(p) as z:
            assert not any(Path(n).suffix.lower() in blocked for n in z.namelist()),rel
            assert set(z.namelist()) <= checkpoint_entries,rel
for name in ['front_view_all_movements.mp4','all_movements.mp4','open_close.mp4','individual_curls.mp4','sequential_fist.mp4','thumb_opposition.mp4','pinch.mp4']:
    assert (ROOT/'robotics/results/upright_finger_movements'/name).is_file()
print(json.dumps(dict(public_files=count,geometry_files=0,construction_sources=0,python_sources_parse=True),indent=2))
