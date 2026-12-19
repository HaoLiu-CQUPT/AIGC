from r07_common import *
import subprocess
if __name__=='__main__':subprocess.run([sys.executable,str(ROOT/'scripts/r07_extract.py'),sys.argv[1],'--smoke'],check=True)
