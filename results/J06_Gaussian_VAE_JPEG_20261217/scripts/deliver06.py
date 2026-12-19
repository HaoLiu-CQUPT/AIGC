from plot06 import *
for f,h in metadata(P/'report_lock.json')['files'].items():verified(P/f,h)
while not (P/'score_done.json').exists():
    assert not metadata(P/'score_status.json')['failed']
    time.sleep(10)
from stats06 import summarize
summarize()
report()
print('OK',utc())
