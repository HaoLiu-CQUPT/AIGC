from r07_common import *
import subprocess
if __name__=='__main__':
 p=Path(CFG['external_phase']);subprocess.run([sys.executable,'-u',str(p/'scripts/ext_pipeline.py')],check=True)
