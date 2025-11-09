# scripts/create_additional_mocks.py
import gzip, os

os.makedirs('data', exist_ok=True)

# --- Create mock process events ---
proc_lines = [
    '1,C625$@DOM1,C625,chrome.exe,Start',
    '2,U123@DOM1,C100,mmp.exe,Start',
    '3,U123@DOM1,C101,svc.exe,Start',
    '4,U124@DOM1,C201,cmd.exe,Start',
    '5,U125@DOM1,C202,notepad.exe,Start',
    '6,U123@DOM1,C100,evil.exe,Start'
]
with gzip.open('data/proc.txt.gz', 'wt') as f:
    for l in proc_lines:
        f.write(l + '\n')

# --- Create mock network flow events ---
flow_lines = [
    '1,5,C100,N1234,C200,80,6,10,500',
    '2,3,C101,N2345,C201,22,6,5,1000',
    '3,0,C200,N3456,C300,443,6,2,200',
    '4,2,C202,N4567,C100,8080,6,3,400'
]
with gzip.open('data/flows.txt.gz', 'wt') as f:
    for l in flow_lines:
        f.write(l + '\n')

# --- Create mock DNS lookups ---
dns_lines = [
    '1,C100,C2109',
    '2,C101,C528',
    '3,C200,malicious.domain.tld',
    '4,C202,C200'
]
with gzip.open('data/dns.txt.gz', 'wt') as f:
    for l in dns_lines:
        f.write(l + '\n')

# --- Create mock redteam attacks ---
red_lines = [
    '3,U123@DOM1,C100,C300'
]
with gzip.open('data/redteam.txt.gz', 'wt') as f:
    for l in red_lines:
        f.write(l + '\n')

print('✅ Created mock proc, flows, dns, redteam in data/')
