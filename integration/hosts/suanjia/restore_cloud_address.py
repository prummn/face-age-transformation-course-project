"""Restore only a provisioned gateway hostname when container DNS is unavailable.

The node-local JSON is not a credential. Validate TLS against the original name
at the supplied address before adding a hosts entry; do not alter DNS servers.
"""
import argparse
import http.client
import ipaddress
import json
from pathlib import Path
import socket
import ssl
import time


def restore(config, hosts=Path('/etc/hosts'), backups=Path('/root/sj-tmp/face-age-bootstrap')):
    hostname=config['hostname'];address=str(ipaddress.ip_address(config['address']))
    if hostname!='api.prummn.site':raise ValueError('Only the provisioned application hostname is supported')
    context=ssl.create_default_context()
    with socket.create_connection((address,443),timeout=8) as sock:
        with context.wrap_socket(sock,server_hostname=hostname) as tls:
            tls.sendall(('GET /healthz HTTP/1.1\r\nHost: '+hostname+'\r\nConnection: close\r\n\r\n').encode())
            response=http.client.HTTPResponse(tls);response.begin()
            if response.status!=200:raise RuntimeError('Application gateway health failed')
            data=json.loads(response.read(4096))
            if data.get('service')!='face-age-cloud' or data.get('status')!='ok':raise RuntimeError('Unexpected gateway identity')
    original=hosts.read_text()
    mappings=[]
    for line in original.splitlines():
        parts=line.split('#',1)[0].split()
        if parts and hostname in parts[1:]:mappings.append(parts[0])
    if mappings==[address]:
        print('Application gateway mapping and TLS verified.');return
    lines=[]
    for line in original.splitlines():
        record,sep,comment=line.partition('#');parts=record.split()
        if parts and hostname in parts[1:]:
            aliases=[name for name in parts[1:] if name!=hostname]
            if aliases:lines.append(' '.join([parts[0],*aliases])+(' #'+comment if sep else ''))
        else:lines.append(line)
    lines.append(address+' '+hostname+' # Face Age application gateway')
    backups.mkdir(parents=True,exist_ok=True)
    (backups/('hosts-before-cloud-'+str(time.time_ns()))).write_text(original)
    hosts.write_text('\n'.join(lines)+'\n')
    print('Application hostname restored after verifying TLS; other hosts and DNS servers preserved.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path)
    args=parser.parse_args();restore(json.loads(args.config.read_text()))
