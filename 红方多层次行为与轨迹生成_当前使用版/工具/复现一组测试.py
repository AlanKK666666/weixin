"""运行一组含A/B/C场景的既有配置；结果写入交接包内全新目录。"""
from pathlib import Path
import argparse,sys,os
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--strategy',required=True,choices=['single_target_focus','decoy_induction','encircle'])
p.add_argument('--backend',required=True,choices=['open','feedback'])
p.add_argument('--output',required=True,help='相对交接包的全新输出目录，建议复现输出/新名称')
a=p.parse_args();base=Path(__file__).resolve().parents[1];project=base/'项目文件';out=(base/a.output).resolve()
if not out.is_relative_to(base/'复现输出') or out.exists():p.error('输出必须是交接包/复现输出下尚不存在的目录')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
sys.path[:0]=[str(project),str(project/'tests')]
import run_seed101_disturbed_compare_20261014 as runner
cell=runner.CELL_OPEN if a.backend=='open' else runner.CELL_FB
backend='open_loop' if a.backend=='open' else 'admm_closed_loop'
runner.run_business_case(out,a.strategy,101,backend,cell)
print('Saved:',out)
