"""Guard tracked content against accidental RAW/full-recording uploads."""
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().split('\0')
allowed={'docs/media/causal-preview-2s.mp4','docs/media/causal-preview-2s.gif'}
for name in filter(None,tracked):
    p=root/name
    assert p.suffix.lower() not in {'.tif','.tiff','.h5','.hdf5','.npy','.npz','.dylib','.so','.dll','.zip'},name
    if p.suffix.lower() in {'.mp4','.gif','.mov','.avi'}:assert name in allowed,name
    assert p.stat().st_size<3_000_000,name
    if p.suffix.lower() in {'.py','.cpp','.md','.json','.csv','.toml','.yml','.cff'}:
        text=p.read_text()
        assert not any('\u0400'<=c<='\u04ff' for c in text),f'Non-English text: {name}'
        private_prefixes=['/'+'Users'+'/', '/'+'Volumes'+'/']
        assert not any(prefix in text for prefix in private_prefixes),f'Local path: {name}'
print('Tracked files checked: no RAW/binaries/full recordings; English text; each file <3 MB.')
