import sys
from torch_npu.profiler.profiler import analyse

if len(sys.argv) == 2 :
    analyse(sys.argv[1])
else :
    print('Usage: python parse_profile.py <profile_path(***ascend_pt)>')
