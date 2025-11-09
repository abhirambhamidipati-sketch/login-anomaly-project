import gzip, os

path = os.path.join('data', 'auth.txt.gz')

def preview(path, n=30):
    if not os.path.exists(path):
        print('File not found:', path)
        return
    if path.endswith('.gz'):
        with gzip.open(path, 'rt', errors='ignore') as f:
            for i, line in enumerate(f):
                if i >= n: break
                print(line.rstrip())
    else:
        with open(path, 'r', errors='ignore') as f:
            for i, line in enumerate(f):
                if i >= n: break
                print(line.rstrip())

if __name__ == '__main__':
    preview(path, n=30)
