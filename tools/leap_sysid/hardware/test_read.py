"""Fake bus only. Verify read order, no writes, abort on malformed frame."""
import sys, types, tempfile, json
from pathlib import Path
from unittest.mock import Mock
from read_only import capture

device=Mock(spec=['openPort','setBaudRate','closePort'])
sdk=Mock(spec=['readTxRx','syncReadTx','readRx'])
sdk.syncReadTx.return_value=0
sys.modules['dynamixel_sdk']=types.SimpleNamespace(PortHandler=lambda name:device,PacketHandler=lambda proto:sdk)
def mock_read(port,axis,address,size):
    b=bytearray(size)
    if address==0:
        b[:2]=(1240).to_bytes(2,'little')
        b[11]=5
    else:
        b[68]=axis
    return b,0,0
sdk.readTxRx.side_effect=mock_read
sdk.readRx.side_effect=lambda port,i,n:mock_read(port,i,64,n)
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/'a'
    capture('fake',2,f)
    rows=list(map(json.loads,f.open()))
    assert rows[-1]['event']=='end' and [r['q'] for r in rows[-2]['rows']]==list(range(16))
    sdk.readRx.side_effect=lambda *args:([], -3001,0)
    try:
        capture('fake',2,Path(tmp)/'b')
    except RuntimeError:
        pass
    else:
        raise AssertionError('bad frame accepted')
    assert device.closePort.call_count==2
print('PASS read order and injected communication error')
