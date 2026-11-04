"""Require successful local relay probes spanning three minutes before training."""
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def main(root):
    first_healthy=None
    probes=0
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        status=None
        try:
            with opener.open('http://127.0.0.1:18183/v1/models',timeout=10) as response:status=response.status
        except urllib.error.HTTPError as error:status=error.code
        except Exception:pass
        healthy=status in (200,401)
        if not healthy:first_healthy=None
        elif first_healthy is None:first_healthy=time.monotonic()
        duration=time.monotonic()-first_healthy if first_healthy is not None else 0
        probes+=1
        event={'phase':'waiting_network_stability','updated_at':time.time(),
               'healthy_probe_span_s':duration,'required_span_s':180,'probes':probes,'http_status':status}
        if duration>=180:
            (root/'network-preflight.json').write_text(json.dumps(event,indent=2))
            return
        temporary=root/'network-status.tmp'
        temporary.write_text(json.dumps(event));temporary.replace(root/'status.json')
        time.sleep(10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
