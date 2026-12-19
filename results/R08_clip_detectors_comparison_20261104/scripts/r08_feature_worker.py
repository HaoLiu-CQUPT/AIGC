from r07_common import *
import subprocess
if __name__=='__main__':
    det=sys.argv[1];lock()
    for args in [[det,'development','--smoke'],[det,'development']]:
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/r08_extract.py'),*args],check=True)
