"""Install the user's existing VPN client in a lab157 network namespace.

No secrets are printed or written to the project. Private client material is
sent over SSH stdin to the user's private directory on the school server.
"""
import base64
import json
from pathlib import Path
import subprocess

SSH = r'C:/Windows/System32/OpenSSH/ssh.exe'


def remote(code):
    process = subprocess.run([SSH, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
        '-o', 'ClearAllForwardings=yes', 'lab157', 'python3 -'], input=code,
        encoding='utf-8', capture_output=True, timeout=90)
    if process.returncode:
        raise RuntimeError('School deployment failed: ' + process.stderr[-1500:])
    print(process.stdout.strip())


def main():
    source = Path('D:/\u670d\u52a1\u5668/OpenVPN/config')
    payload = {}
    for name in ('ca.crt', 'qh-sunjh-openvpn.crt', 'qh-sunjh-openvpn.key'):
        payload[name] = base64.b64encode((source/name).read_bytes()).decode('ascii')
    # Preserve the existing authentication/transport options; strip Windows
    # routing behavior. Never execute arbitrary up/down hooks from a profile.
    allowed = {'client','dev','proto','remote','resolv-retry','nobind','persist-key',
               'persist-tun','ca','cert','key','comp-lzo','cipher','auth',
               'remote-cert-tls','keepalive','ping','ping-restart','sndbuf','rcvbuf'}
    lines = []
    for raw in (source/'qh-sunjh-openvpn.ovpn').read_text(encoding='utf-8-sig').splitlines():
        line=raw.strip()
        if not line or line.startswith(('#',';')):
            continue
        if line.split()[0] in allowed:
            lines.append(line)
    lines += ['route-nopull', 'route 192.168.2.241 255.255.255.255',
              'auth-nocache', 'verb 3']
    payload['client.ovpn'] = base64.b64encode(('\n'.join(lines)+'\n').encode()).decode()
    code = '''
import base64,json,os,subprocess
from pathlib import Path
os.umask(0o077)
private=Path.home()/'.config/example2skill/a100-vpn'
data=Path('/data/sunjh/example2skill/network')
private.mkdir(parents=True,exist_ok=True,mode=0o700)
data.mkdir(parents=True,exist_ok=True,mode=0o700)
for name,encoded in PAYLOAD.items():
 p=private/name;p.write_bytes(base64.b64decode(encoded));p.chmod(0o600)
(private/'known_hosts').write_text('e2s-laba100 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIRLlVkK5aLlN0040jSGqIh+YkLn610l5N8oXe4YWmaD\\n')
boot=data/'vpn-container.sh'
boot.write_text("""#!/bin/bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! command -v openvpn >/dev/null || ! command -v socat >/dev/null; then
  apt-get update > /data/install.log 2>&1
  apt-get install -y --no-install-recommends openvpn socat >> /data/install.log 2>&1
fi
cd /private
openvpn --config client.ovpn --log-append /data/openvpn.log &
vpn_pid=$!
socat TCP-LISTEN:22241,reuseaddr,fork TCP:192.168.2.241:22 > /data/ssh-proxy.log 2>&1 &
proxy_pid=$!
trap 'kill "$vpn_pid" "$proxy_pid" 2>/dev/null || true' EXIT TERM INT
wait -n "$vpn_pid" "$proxy_pid"
""")
boot.chmod(0o700)
name='e2s-sunjh-a100-vpn'
p=subprocess.run(['docker','container','inspect',name],capture_output=True,text=True)
if p.returncode==0:
 raise RuntimeError('Existing VPN container requires inspection, refusing overwrite')
args=['docker','run','-d','--name',name,'--restart','unless-stopped',
 '--cap-drop','ALL','--cap-add','NET_ADMIN','--cap-add','NET_RAW',
 '--cap-add','SETUID','--cap-add','SETGID','--cap-add','CHOWN',
 '--cap-add','DAC_OVERRIDE','--cap-add','FOWNER',
 '--device','/dev/net/tun','--security-opt','no-new-privileges',
 '--log-driver','none','-p','127.0.0.1:22241:22241',
 '-v',str(private)+':/private:ro','-v',str(data)+':/data',
 '-v',str(data/'apt-cache')+':/var/cache/apt',
 '-v',str(data/'apt-lists')+':/var/lib/apt/lists',
 'ubuntu:24.04','/bin/bash','/data/vpn-container.sh']
for d in ('apt-cache','apt-lists'):(data/d).mkdir(exist_ok=True)
p=subprocess.run(args,capture_output=True,text=True,timeout=30)
if p.returncode:raise RuntimeError(p.stderr[-1000:])
print(json.dumps({'container':name,'started':True,'profile_directory':str(private),
 'data_directory':str(data),'host_default_route_changed':False,'proxy_bind':'127.0.0.1:22241'}))
'''
    remote('PAYLOAD='+repr(payload)+'\n'+code)


if __name__ == '__main__':
    main()
