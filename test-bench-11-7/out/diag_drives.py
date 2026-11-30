import ctypes, string

mask = ctypes.windll.kernel32.GetLogicalDrives()
drives = [c for c in string.ascii_uppercase if mask & (1 << (ord(c) - ord('A')))]
print("logical drives:", drives)
print("G present in bitmask:", 'G' in drives)

# if G present, probe a few paths
if 'G' in drives:
    import os
    for p in ["G:\\", "G:\\My Drive", "G:\\My Drive\\School"]:
        print(repr(p), os.path.exists(p), os.path.isdir(p))
