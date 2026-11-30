"""E244: second registered E241 FP32 numerical-recovery batch."""
import sys,json
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1])]
from experiments import e243_e241_recovery as Q
Q.STUDY='E244';Q.PREFIX='e244';Q.RUNNER='experiments/e244_e241_recovery.py'
Q.ROOT=Q.REPO/'results/reports/crypto/e244_e241_recovery'
Q.SCR=Path('/scratch/danielco/e244_e241_recovery')
if __name__=='__main__':
 if sys.argv[1]=='worker':Q.worker()
 elif sys.argv[1]=='prepare':Q.prepare()
 else:Q.supervise()
